"""Offline inference analysis. Keep images as statistical units and separate the five commits."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import statistics as st

import numpy as np

from .build import RESULTS
from .graph_report import by
from .nms_assets import MODELS, TWO_STAGE, verify
from .nms_cases import (CONFIGS, FULL, LOCAL, PAIRS, contrasts, full_arms, local_arms,
                        pairs, requests, scope_arm, seed, setting, sites)
from .nms_design import implementation
from .nms_validate import details, passed, path_info, phase_records, source
from .stats import lower_rank, write_csv

KEY = ("model", "config", "pr", "name", "phase", "scope")
LEVELS = ("loss", "gain", "bounded", "open", "invalid", "unstable", "inactive")


def fields(row, keys):
    return {k: row[k] for k in keys}


def median(x):
    return float(np.median(x))


def paired(samples, pair):
    a, d, b = (np.asarray(samples[k], dtype=float) for k in (pair.old, pair.duplicate, pair.new))
    return dict(old_us=median(a), dup_us=median(d), new_us=median(b), aa=median(d/a),
                aa_us=median(d-a), ratio=median(b/a), ratio_dup=median(b/d), delta=median(b-a),
                delta_dup=median(b-d), query_us=float((a+b+d).sum()))


def components(samples, pair):
    a, d, b = (np.asarray(samples[k], dtype=float) for k in (pair.old, pair.duplicate, pair.new))
    first, second = (np.asarray(samples[scope_arm(pair.pr,k)], dtype=float) for k in ("rpn","roi"))
    return dict(extra=median((b-first)/a), extra_dup=median((b-first)/d),
                residual=median((b-first-second+a)/a), residual_dup=median((b-first-second+d)/d))


def triplet(pair):
    return pair.old, pair.duplicate, pair.new


def ready(m, spec):
    return all(m[key] for key in ("stock", *triplet(spec)))


def active(info, paths, old, new):
    if info["n"] == 0:
        return False
    a, b = [paths[lab] for lab in (old,new)]
    return a["path"] != b["path"] or a["native"] != b["native"]


def site(block, tags, name, out, smoke):
    k = local_arms()
    marked, = [t for t in block if t["kind"] == "site" and t["phase"] == name]
    info, paths = marked["info"], marked["paths"]
    details(info, paths, k)
    checks, mem, time = phase_records(block, name, k, 3 if smoke else LOCAL, 1, 1 if smoke else 3, info)
    ok = {arm:passed(info, paths, checks, arm) for arm in k}
    exact = {arm:all(v[arm]["exact"] for v in checks) for arm in k}
    same = {arm:all(v[arm]["same_set"] for v in checks) for arm in k}
    pos = dict(**tags, phase=name)
    out["calls"].append(dict(**pos, **{h:v for h,v in info.items() if h!="sizes"},
                             sizes="|".join(map(str,info["sizes"]))))
    for arm in k:
        out["arms"].append(dict(**pos, arm=arm, valid=int(ok[arm]), median_us=st.median(time["samples"][arm]),
                                peak_bytes=mem[arm], exact=int(exact[arm]), same_set=int(same[arm]),
                                **(path_info(paths,arm) if arm!="stock" else {})))
    for spec in pairs():
        a, b = paths[spec.old], paths[spec.new]
        record = dict(**pos, scope="site", pr=spec.pr, name=spec.name, n=info["n"],
                      nclasses=info["nclasses"], kept=info["kept"], occupancy=info["occupancy"],
                      old_path=a["path"], new_path=b["path"], active=int(active(info,paths,spec.old,spec.new)),
                      valid=int(ready(ok,spec)), visible=int(ready(exact,spec)), same_set=int(ready(same,spec)),
                      nonpositive=info["invalid_area"], ties=info["ties"], kept_ties=info["kept_ties"],
                      **paired(time["samples"],spec))
        out["requests"].append(record)
    return info, paths, ok


def model_block(block, tags, out, image, smoke):
    model, cfg = tags["model"], tags["config"]
    head = block[0]
    assert all(x["slot"] == tags["slot"] and x["config"] == cfg for x in block)
    positions = sites(model)
    cap = setting(model,cfg)
    assert head["params"] == dict(threshold=cap[0], cap=cap[1]) and head["image"] == image
    assert head["shape"] == [3, int(image["height"]), int(image["width"])]
    assert set(head["output"]) == ({"labels","boxes","scores","masks"} if model=="mask"
                                   else {"labels","boxes","scores"})
    assert len([t for t in block if t["kind"] == "site"]) == len(positions)
    assert Counter(q["phase"] for q in block if q["kind"] == "time") == Counter((*positions, "full"))
    entries = {p:site(block, tags, p, out, smoke) for p in positions}
    plans = full_arms(model)
    repeats, warm = (3,1) if smoke else (FULL,2)
    checks, mem, time = phase_records(block, "full", tuple(plans), repeats, 1, warm)
    bindings, = [v for v in block if v["kind"] == "bindings"]
    assert bindings["total"] == len(plans)*(1+repeats+warm)*len(positions)
    samples = time["samples"]
    out["images"].append(dict(**tags, **head["params"], tensor=head["tensor"],
                              sites=len(positions), detections=head["output"]["boxes"][0],
                              stock_us=st.median(samples["stock"]), stock_peak=mem["stock"]))
    visible, exact, same_set, usable = {}, {}, {}, {}
    for arm, selection in plans.items():
        direct = True
        final, same, original = True, True, True
        for chk in checks:
            row = chk[arm]
            assert row["final"] == all(row["fields"].values())
            assert row["exact"] == (row["final"] and all(x["exact"] and x["inputs"] for x in row["sites"]))
            for j, ref in zip(positions, row["sites"], strict=True):
                if ref["inputs"]:
                    assert ref["boxes"] == entries[j][0]["n"]
                if ref["exact"]:
                    assert ref["same_set"] and ref["kept"] == entries[j][0]["kept"]
            direct &= row["exact"]
            final &= row["final"]
            same &= all(x["same_set"] for x in row["sites"])
            original &= all(x["inputs"] for x in row["sites"])
        replay = all(entries[pos][2][label] for pos,label in zip(positions,selection,strict=True))
        visible[arm], exact[arm], same_set[arm], usable[arm] = final, direct, same, direct and replay
        out["arms"].append(dict(**tags, phase="full", arm=arm, valid=int(usable[arm]),
                                exact=int(direct), same_set=int(same), inputs=int(original), final=int(final),
                                replay=int(replay), peak_bytes=mem[arm], median_us=st.median(samples[arm])))
    for scope, spec in contrasts(model):
        act = 0
        for pos, label in zip(positions, plans[spec.new], strict=True):
            info, paths, _ = entries[pos]
            act += active(info, paths, spec.old, label)
        row = dict(**tags, phase="full", scope=scope, pr=spec.pr, name=spec.name,
                   n=sum(x[0]["n"] for x in entries.values()), active=int(act>0), touched=act,
                   valid=int(ready(usable,spec)), visible=int(ready(visible,spec)),
                   baseline=int(all(usable[k] for k in ("stock",spec.old,spec.duplicate))),
                   exact=int(ready(exact,spec)), same_set=int(ready(same_set,spec)),
                   nonpositive=sum(x[0]["invalid_area"] for x in entries.values()),
                   ties=sum(x[0]["ties"] for x in entries.values()),
                   kept_ties=sum(x[0]["kept_ties"] for x in entries.values()),
                   **paired(samples,spec))
        if scope == "all" and spec.pr and len(positions)==2:
            row.update(components(samples,spec))
            extra = [scope_arm(spec.pr,p) for p in positions]
            row["both_valid"] = int(row["valid"] and all(usable[v] for v in extra))
        out["requests"].append(row)


def collect(root, smoke=False, models=MODELS, runs=None):
    verify()
    out = {k:[] for k in ("images","calls","arms","requests")}
    runs = range(1 if smoke else 3) if runs is None else runs
    for model in models:
        for r in runs:
            tags = dict(model=model,run=r)
            blocks = source(root/f"{model}-{r}.jsonl.gz", dict(**tags,smoke=smoke), seed(model,r))
            for (image,cfg), block in zip(requests(model,r,smoke),blocks,strict=True):
                case = dict(**tags,config=cfg,slot=int(image["slot"]),image_id=int(image["image_id"]))
                model_block(block, case, out, image, smoke)
            print("Audited", model, r, len(blocks),flush=True)
    for _, representations in by(out["images"], ("slot",)).items():
        assert len({x["image_id"] for x in representations})==1
    for _, representations in by(out["images"], ("slot","model")).items():
        assert len({x["tensor"] for x in representations})==1
    return out


def order(values, count=2):
    v = np.sort(np.asarray(values, dtype=float))
    k = lower_rank(len(v), count)
    assert k>0 and np.isfinite(v).all()
    return median(v), float(v[k-1]), float(v[-k])


def medians(rows, key, run):
    return st.median(x[key] for x in rows if x["run"]==run)


def envelopes(rows, key):
    assert all(sum(x["run"]==r for x in rows) == 12 for r in range(3))
    stats = {(r,k):order([t[k] for t in rows if t["run"]==r])
             for k in (key,key+"_dup") for r in (1,2)}
    return dict(point=st.mean(stats[r,key][0] for r in (1,2)),
                lo=min(t[1] for t in stats.values()), hi=max(t[2] for t in stats.values()))


def stable(rows):
    local = rows[0]["phase"] != "full"
    for r in (1,2):
        ratio = medians(rows,"aa",r)
        if local:
            if (ratio < 1/1.05 or ratio > 1.05) and abs(medians(rows,"aa_us",r)) >= 2:
                return False
        elif not .99 < ratio < 1.01:
            return False
    return True


def classify(rows, stats, margin=.01, valid="valid", use_activity=True):
    if not all(t[valid] for t in rows):
        return "invalid"
    if not stable(rows):
        return "unstable"
    if use_activity and not any(t["active"] for t in rows if t["run"] in (1,2)):
        return "inactive"
    local = rows[0]["phase"] != "full"
    lo, hi = (1/1.1, 1.20) if local else (1-margin, 1+margin)
    if stats["lo"] > hi:
        return "loss"
    if stats["hi"] < lo or (local and stats["hi"] == lo):
        return "gain"
    if stats["lo"] >= lo and stats["hi"] <= hi and not local:
        return "bounded"
    return "open"


def certified(rows, key="ratio"):
    regular = [t for t in rows if t["run"] != 0]
    assert len(regular) == 24
    both = [order([x[k] for x in regular],105*2*2) for k in (key,key+"_dup")]
    return min(t[1] for t in both), max(t[2] for t in both)


def results(requests):
    for _, rows in sorted(by(requests, KEY).items()):
        head = rows[0]
        assert len(rows) == len({x["slot"] for x in rows}) == 36
        cost = envelopes(rows,"ratio")
        delta = envelopes(rows,"delta")
        label = classify(rows,cost)
        info = dict(**fields(head,KEY), decision=label, decision2=classify(rows,cost,.02),
                    all_paths=classify(rows,cost,use_activity=False),
                    ratio=cost["point"], lo=cost["lo"], hi=cost["hi"], delta=delta["point"],
                    delta_lo=delta["lo"], delta_hi=delta["hi"],
                    old_us=st.mean(medians(rows,"old_us",r) for r in (1,2)),
                    new_us=st.mean(medians(rows,"new_us",r) for r in (1,2)),
                    screen=medians(rows,"ratio",0), aa1=medians(rows,"aa",1), aa2=medians(rows,"aa",2),
                    valid=sum(x["valid"] for x in rows), visible=sum(x["visible"] for x in rows),
                    same_set=sum(x["same_set"] for x in rows),
                    active=sum(x["active"] for x in rows if x["run"]>0),
                    screen_active=sum(x["active"] for x in rows if x["run"]==0),
                    nonpositive=sum(x["nonpositive"]>0 for x in rows),
                    ties=sum(x["ties"]>0 for x in rows), kept_ties=sum(x["kept_ties"]>0 for x in rows))
        if head["phase"] == "full":
            info["final_only"] = classify(rows,cost,valid="visible")
            info["exact"] = sum(x["exact"] for x in rows)
            if head["pr"] and head["scope"]=="all":
                l,h = certified(rows)
                info.update(pooled_lo=l, pooled_hi=h,
                            strict_loss=int(label=="loss" and l>1.01),
                            strict_gain=int(label=="gain" and h<.99))
            if "extra" in head:
                for name in ("extra", "residual"):
                    value = envelopes(rows,name)
                    info.update({name+"_"+k:v for k,v in value.items()})
                info["both_valid"] = sum(t["both_valid"] for t in rows)
        yield info


def summaries(rows):
    for (pr, name, phase, scope), block in sorted(by(rows,("pr","name","phase","scope")).items()):
        for cfg in (*CONFIGS,"all"):
            cells = [q for q in block if cfg=="all" or q["config"]==cfg]
            for key in ["decision", "decision2"] if phase=="full" else ["decision"]:
                tally = Counter(q[key] for q in cells)
                assert set(tally) <= set(LEVELS)
                yield dict(pr=pr,name=name,phase=phase,scope=scope,config=cfg,outcome=key,
                           total=len(cells), across_all_valid=sum(x["valid"]==36 for x in cells),
                           all_final=sum(x["visible"]==36 for x in cells), no_switch=sum(x["active"]==0 for x in cells),
                           positive_boxes=sum(x["nonpositive"]==0 for x in cells),
                           **{k:tally[k] for k in LEVELS})


def main(args):
    selected = args.model or MODELS
    out = collect(args.smoke or RESULTS/"nms_models",bool(args.smoke),selected,
                  [args.run] if args.run is not None else None)
    print("Arm audit",Counter(t["valid"] for t in out["arms"]))
    if args.smoke or args.model or args.run is not None:
        return
    assert len(out["images"]) == 36*21 and len(out["calls"]) == 36*30
    out["effects"] = list(results(out["requests"]))
    assert sum(bool(t["pr"]) and t["scope"]=="all" for t in out["effects"])==105
    out["summary"] = list(summaries(out["effects"]))
    from .nms_budget import budgets, pricing, additive
    out["budgets"] = list(budgets(out["requests"],out["effects"]))
    out["pricing"] = list(pricing(out["budgets"]))
    out["additive"] = list(additive(out["requests"],out["effects"]))
    for name, rows in out.items():
        write_csv(RESULTS/"tables"/f"nms_model_{name}.csv",rows)
        print("nms_model_"+name,len(rows))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",type=Path)
    cli.add_argument("--model",nargs="+",choices=MODELS)
    cli.add_argument("--run",type=int,choices=range(3))
    main(cli.parse_args())
