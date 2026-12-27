"""Audit and analyze historical Torchvision NMS kernels and dispatch experiments on CPU."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import statistics as st

import numpy as np

from .build import HERE, RESULTS
from .design import read
from .graph_report import by
from .nms_design import (
    ARMS, LAUNCHES, PANELS, REPEATS, THRESHOLD, THRESHOLDS,
    counts, family, generated, implementation, input_seed, inputs, labels,
    preflight, public_pair, seed, stages)
from .nms_validate import details, output, passed, path_info, phase_records, source
from .stats import lower_rank, pair, write_csv

LOSSES = 1.20
GAINS = 1/1.10
STATUS = ("loss", "gain", "open", "invalid", "unstable", "inactive")


@lru_cache(None)
def rank(panel):
    return lower_rank(REPEATS, family(panel))


def order_info(a, b, k):
    ratios = np.sort(np.asarray(b)/np.asarray(a))
    assert k > 0
    return dict(order_lo=float(ratios[k-1]), order_hi=float(ratios[-k]))


def compare(time, names, eligibility, base, smoke):
    samples = time["samples"]
    k = 1 if smoke else rank(base["panel"])
    for contrast in names:
        o, d, n = contrast.old, contrast.duplicate, contrast.new
        a, m, b = samples[o], samples[d], samples[n]
        vals = pair(a, b)
        repeat = pair(m, b)
        aa = pair(a, m)
        active = True
        if contrast.pr in (3426, 4990, 8925) or contrast.name == "earlier":
            active = ARMS[o].path(base["n"]) != ARMS[n].path(base["n"])
        valid = all(eligibility[h] for h in (o, d, n))
        stable = 1/1.05 <= aa["ratio"] <= 1.05 or abs(aa["delta"]) < 2
        first = [v.index(o) < v.index(n) for v in time["order"]]
        item = dict(**base, pr=contrast.pr, name=contrast.name, old=o, new=n,
                    active=int(active), valid=int(valid), stable=int(stable),
                    aa=aa["ratio"], aa_us=aa["delta"], first=sum(first), **vals,
                    rank=k, **order_info(a,b,k))
        item.update({"dup_"+h: v for h,v in {**repeat, **order_info(m,b,k)}.items()})
        yield item


def decision(raw, prefix=""):
    first, *test = sorted(raw, key=lambda v:v["run"])
    assert [x["run"] for x in (first, *test)] == [0,1,2]
    if not all(x["valid"] for x in raw):
        return "invalid"
    if not all(x["stable"] for x in test):
        return "unstable"
    if not first["active"]:
        return "inactive"
    if first["ratio"] > LOSSES and min(x[d+prefix+"lo"] for x in test for d in ("", "dup_")) > LOSSES:
        return "loss"
    if first["ratio"] <= GAINS and max(x[d+prefix+"hi"] for x in test for d in ("", "dup_")) <= GAINS:
        return "gain"
    return "open"


def effects(runs):
    for _,group in sorted(by(runs, ("key", "phase", "name")).items()):
        a, b, c = sorted(group, key=lambda x:x["run"])
        assert [x["run"] for x in (a,b,c)] == [0,1,2]
        constant = ("key","panel","phase","name","pr","old","new","n","geometry",
                    "classes","distribution","active","rank")
        assert all(a[k] == b[k] == c[k] for k in constant)
        row = {k:a[k] for k in constant}
        row.update(decision=decision(group), strict=decision(group, "order_"),
                   screen=a["ratio"], valid=min(t["valid"] for t in group),
                   stable=min(t["stable"] for t in (b,c)), aa_max=max(abs(t["aa"]-1) for t in (b,c)))
        row.update({k:(b[k]+c[k])/2 for k in ("ratio","old_us","new_us","delta")})
        for k,fn in (("lo",min),("hi",max),("delta_lo",min),("delta_hi",max),
                     ("order_lo",min),("order_hi",max)):
            row[k] = fn(t[d+k] for t in (b,c) for d in ("","dup_"))
        row["loss_2us"] = int(row["decision"] == "loss" and row["delta_lo"] > 2)
        yield row


@lru_cache(None)
def panel_values():
    vals = {(int(q["n"]), int(q["classes"]), q["arm"]): q for q in read(HERE/"nms_public.csv")}
    assert len(vals) == 42
    return vals


def replay(block, x, base, valid, smoke):
    history = [t for t in block if t["kind"] == "history"]
    expected = public_pair(x) if x.panel == "public" else ()
    assert sorted(t["arm"] for t in history) == sorted(expected)
    for t in history:
        name = t["arm"]
        which = name[1:] if x.classes else name
        q = panel_values()[x.n, x.classes, which]
        v = np.sort(np.asarray(t["samples"], dtype=float)) / 1e3
        assert len(v) == (1 if smoke else 30) and min(v)>0 and np.isfinite(v).all()
        yield dict(**base, pr=int(q["pr"]), arm=which,
                   reported_ms=float(q["median_ms"]), reported_sd_ms=float(q["spread_ms"]),
                   measured_ms=float(v[(len(v)-1)//2]),
                   sd_ms=float(np.std(v, ddof=1)) if not smoke else 0, valid=int(valid[name]))


def audit_case(x, block, r, smoke, out):
    assert all(t["key"] == x.key for t in block)
    head = block[0]
    assert head["case"] == asdict(x) and head["input_seed"] == input_seed(x, 3 if smoke else r)
    info, paths = head["info"], head["paths"]
    phase = "batch" if x.classes else "one"
    plan = stages(x)
    details(info, paths, labels(plan[phase]))
    output(info, head["reference"])
    assert info["n"] == x.n and info["threshold"] == THRESHOLD and info["invalid_area"] == 0
    if x.panel != "public":
        assert info["ties"] == 0 and info["sizes"] == counts(generated(x)[1])
        expected = {"same": max(x.classes,1), "groups": 16, "disjoint": x.n}[x.geometry]
        assert info["kept"] == expected
    assert {q["phase"] for q in block if q["kind"] == "time"} == set(plan)
    if x.panel == "ordinary":
        shared, = [t for t in block if t["kind"] == "shared"]
        assert shared["skipped"] and shared["exact"] and shared["words"] == x.n*((x.n+63)//64)
    base = dict(key=x.key, run=r, **asdict(x))
    out["inputs"].append(dict(**base, **{k:v for k,v in info.items() if k not in ("sizes","n")},
                              reference=int(head["reference"]["exact"]),
                              sizes="|".join(map(str,info["sizes"]))))
    for step, pairs in plan.items():
        names = labels(pairs)
        repeats = 3 if smoke else REPEATS
        inner = (2 if smoke else LAUNCHES) if step == "mask" else 1
        checks, memory, timed = phase_records(block, step, names, repeats, inner, 1 if smoke else 3,
                                             info if step != "mask" else None)
        eligible = {}
        for label in names:
            if step == "mask":
                for data in checks:
                    test = data[label]
                    assert test["words"] == x.n*((x.n+63)//64)
                    assert test["skipped"] == (implementation(label) in ("skip", "skip_mul"))
            observed = paths if step == phase else {}
            ok = head["reference"]["exact"] and passed(info, observed, checks, label)
            eligible[label] = ok
            out["arms"].append(dict(**base, phase=step, arm=label, valid=int(ok),
                                   median_us=st.median(timed["samples"][label]), peak_bytes=memory[label],
                                   exact=int(all(c[label]["exact"] for c in checks)),
                                   **(path_info(paths, label) if observed else {})))
        out["runs"].extend(compare(timed, pairs, eligible, dict(**base, phase=step), smoke))
        if step == phase:
            out["replay"].extend(replay(block, x, base, eligible, smoke))


def collect(root, smoke):
    tables = {name: [] for name in ("inputs", "arms", "replay", "runs")}
    for panel in PANELS:
        for r in range(1 if smoke else 3):
            file = root/f"{panel}-{r}.jsonl.gz"
            parts = source(file, dict(run=r, panel=panel, smoke=smoke), seed(panel, 3 if smoke else r), True)
            index = {b[0]["key"]:b for b in parts}
            target = [x for x in inputs(panel) if not smoke or preflight(x)]
            assert len(index) == len(parts) == len(target)
            for x in target:
                audit_case(x, index[x.key], r, smoke, tables)
            print(panel, r, "inputs", len(target), flush=True)
    for key, rows in by(tables["inputs"], ("run","n")).items():
        generated_cases = [q for q in rows if q["panel"] != "public"]
        if generated_cases:
            assert len({q["scores"] for q in generated_cases}) == 1
        for geom, group in by(generated_cases, ("geometry",)).items():
            assert len({q["boxes"] for q in group}) == 1
    for key, rows in by(tables["inputs"], ("key",)).items():
        if not smoke:
            assert len({q["scores"] for q in rows}) == 3
    return tables


def summary(eff):
    keys = ("panel", "phase", "pr", "name")
    for _, group in sorted(by(eff, keys).items()):
        total = Counter(q["decision"] for q in group)
        assert set(total) <= set(STATUS)
        usable = [q["ratio"] for q in group if q["decision"] in ("loss", "gain", "open")]
        yield dict(**{k: group[0][k] for k in keys}, total=len(group), usable=len(usable),
                   switches=sum(q["active"] for q in group), **{k: total[k] for k in STATUS},
                   loss_2us=sum(q["loss_2us"] for q in group),
                   strict_loss=sum(q["strict"]=="loss" for q in group),
                   strict_gain=sum(q["strict"]=="gain" for q in group),
                   minimum=min(usable, default=None), maximum=max(usable, default=None))


def relation(a,b):
    return dict(key_a=a["key"], key_b=b["key"], decision_a=a["decision"], decision_b=b["decision"],
                ratio_a=a["ratio"], ratio_b=b["ratio"], old_a=a["old_us"], old_b=b["old_us"],
                new_a=a["new_us"], new_b=b["new_us"], old_jump=b["old_us"]/a["old_us"],
                new_jump=b["new_us"]/a["new_us"],
                reversal=int({a["decision"],b["decision"]}=={"loss","gain"}),
                strict_flip=int({a["strict"],b["strict"]}=={"loss","gain"}))


def contrasts(eff):
    data = [q for q in eff if q["panel"] != "public"]
    for (panel, phase, name), group in sorted(by(data, ("panel", "phase", "name")).items()):
        pr = group[0]["pr"]
        key = dict(panel=panel, phase=phase, name=name, pr=pr)
        # Fixed N, changing only the grouping or only the category inputs.
        for (n,), cells in by(group, ("n",)).items():
            for a,b in combinations(cells,2):
                if a["geometry"] == b["geometry"]:
                    if a["distribution"] == b["distribution"]:
                        label = "classes"
                    elif a["classes"] == b["classes"]:
                        label = "skew"
                    else:
                        continue
                elif (a["distribution"],a["classes"]) == (b["distribution"],b["classes"]):
                    label = "geometry"
                else:
                    continue
                yield dict(**key, factor=label, n=n, **relation(a,b))
        for _, rows in sorted(by(group, ("geometry", "distribution", "classes")).items()):
            lookup = {t["n"]:t for t in rows}
            for n in (THRESHOLDS if panel=="batched" else (64,128)):
                for small, large in ((n-1,n), (n,n+1)):
                    yield dict(**key, factor="one_more", n=n, from_n=small, to_n=large,
                               **relation(lookup[small],lookup[large]))


def linked(eff):
    """Same inputs across commits. Never divide old/new times taken from different commits."""
    selected = [q for q in eff if q["panel"] != "public"]
    for (panel, key), rows in sorted(by(selected, ("panel","key")).items()):
        m = {(r["phase"],r["name"]): r for r in rows}
        if panel == "ordinary":
            pairs = (("front", ("one","p1704"), ("mask","p1704")),
                     ("tail", ("one","p8766"), ("suffix","p8766")),
                     ("triangle", ("mask","p1704"), ("mask","triangle")),
                     ("multiplication", ("mask","p1704"), ("mask","threshold")))
        else:
            pairs = (("dispatch", ("batch","earlier"), ("batch","p8925")),
                     ("forced", ("batch","host_path"), ("batch","device_path")),
                     ("native", ("batch","only_loop"), ("batch","only_offset")),
                     ("thresholds", ("batch","p3426"), ("batch","p8925")))
        for kind,i,j in pairs:
            a,b = m[i],m[j]
            assert a["key"] == b["key"]
            v = relation(a,b)
            del v["old_jump"], v["new_jump"]
            yield dict(panel=panel, contrast=kind, a="/".join(i), b="/".join(j), **v)


def public(tables):
    data = tables["effects"]
    ys = {r["key"]:r for r in data if r["panel"] == "public" and r["pr"]}
    plan = {r["key"]:r for r in data if r["panel"] == "public" and r["name"] == "device_path"}
    details_by_input = by([t for t in tables["inputs"] if t["panel"]=="public"], ("key",))
    for (key,), rows in sorted(by(tables["replay"], ("key",)).items()):
        by_arm = by(rows, ("arm",))
        n, c = rows[0]["n"],rows[0]["classes"]
        a,b = ("loop","offset") if c else ("host","device")
        old, new = by_arm[(a,)],by_arm[(b,)]
        pred = plan[key] if c else ys[key]
        pub_a, pub_b = old[0]["reported_ms"], new[0]["reported_ms"]
        here = [b1["measured_ms"]/a1["measured_ms"] for a1,b1 in zip(old,new,strict=True)]
        sample = details_by_input[(key,)]
        q = ys[key]
        assert len(here) == 3
        yield dict(pr=q["pr"], key=key, n=n, classes=c, old=a, new=b, public_old_ms=pub_a,
                   public_new_ms=pub_b, public_ratio=pub_b/pub_a, history_median=st.median(here),
                   history_min=min(here), history_max=max(here), same_faster_arm=int(
                       all((r<1)==(pub_b<pub_a) for r in here)),
                   active=q["active"], actual_ratio=q["ratio"], decision=q["decision"],
                   paired_ratio=pred["ratio"], paired_decision=pred["decision"],
                   kept_min=min(t["kept"] for t in sample), kept_max=max(t["kept"] for t in sample),
                   labels_min=min(t["nclasses"] for t in sample), labels_max=max(t["nclasses"] for t in sample),
                   valid=min(t["valid"] for t in rows))


def main(smoke=None, dest=RESULTS/"tables"):
    tables = collect(smoke or RESULTS/"nms_bench", bool(smoke))
    bad = sum(not x["valid"] for x in tables["arms"])
    print("Arm comparisons outside criteria",bad,"of",len(tables["arms"]),flush=True)
    if smoke:
        return
    tables["effects"] = list(effects(tables["runs"]))
    assert len(tables["effects"]) == sum(family(p)//8 for p in PANELS)
    tables["summary"] = list(summary(tables["effects"]))
    tables["contrasts"] = list(contrasts(tables["effects"]))
    tables["linked"] = list(linked(tables["effects"]))
    tables["public_comparison"] = list(public(tables))
    assert len(tables["public_comparison"]) == 21
    assert len(tables["inputs"]) == 3*(21+48+168)
    for name, rows in tables.items():
        out = dest/f"nms_{name}.csv"
        assert rows and out != HERE/"nms_public.csv"
        write_csv(out,rows)
        print(out.name,len(rows))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    main(p.parse_args().smoke)
