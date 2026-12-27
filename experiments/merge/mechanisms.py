"""Recover paired controlled contrasts, numerical checks and developer gates."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics as st


from .build import RESULTS
from .graph_report import ROOT, by
from .stats import data, pair, write_csv

AXES = {
    "air": ("study", "index", "b", "v", "p", "distribution", "documented", "blocks_row"),
    "group": ("batch", "channels", "per_group", "length", "width", "boundary", "shift"),
    "logic": ("pr", "length", "inner_width", "pattern"),
    "rank_local": ("index", "tokens", "hidden", "vocab", "tp", "dtype", "pattern", "ci"),
    "controls": ("case", "index", "name", "t", "h", "dtype", "symmetric", "offset", "mod64",
                 "m", "n", "k", "e", "topk", "g", "block_n", "block_m", "block_k", "old_tail", "new_tail")
}
KEYS = {
    "air": ("study", "index", "b", "v", "p", "distribution"),
    "group": AXES["group"],
    "logic": AXES["logic"],
    "rank_local": ("index",),
    "controls": ("case", "index"),
}
EXPECTED = {"air": 24*2+144, "group": 7*3+60*2, "logic": 2*16*8*2, "rank_local": 22*3}
CONTRASTS = {
    "group": [("old_small", "old_large"), ("new_small", "new_large"),
              ("old_large", "new_large"), ("old_small", "new_small"),
              ("new", "divisor"), ("new", "both"), ("new", "size"), ("new", "channels")],
    "logic": [("new", "nobreak"), ("nobreak", "unmasked")],
    "air": [("new", f"force{i}") for i in (0, 1, 2, 4, 8, 16)],
    "controls": [("new", "probe"), ("new", "release"), ("new", "new_trim"),
                 ("old_trim", "new_trim"), ("cap", "new"), ("cap_trim", "new_trim"),
                 ("old_trim", "cap_trim"), ("cap", "cap_trim"),
                 *(("new", "v"+str(i)) for i in [1, 4, 8])],
    "rank_local": [],
}


def check(study, x):
    if study == "air":
        a, b = x["pair"], x["reference"]
        return dict(valid=int(a["passed"] and b["passed"]), pair_ok=int(a["passed"]),
                    exact=int(a["exact"]), support=a.get("support_xor"), tv_max=a.get("tv_max"),
                    stock_support=b.get("support_xor"), stock_tv=b.get("tv_max"),
                    ref_ok=int(b["passed"]), top1=b.get("same_top1"), kept=x["kept"])
    out = dict(valid=int(x["passed"]), exact=int(x.get("exact", x["passed"])))
    if x.get("launch"):
        out.update(x["launch"])
    if study == "group":
        out["ref_l2"] = max(r["rel_l2"] for r in x["reference"])
    if study == "controls" and "outputs" in x:
        out["outputs"] = len(x["outputs"])
        out["output0_exact"] = x["outputs"][0]["exact"]
    return out


def arm_pairs(samples, kind):
    yield from (("old", key) for key in samples if key != "old")
    for a, b in CONTRASTS[kind]:
        if a in samples and b in samples:
            yield a, b


def extract(kind, records):
    assert not any(x.get("smoke") for x in records)
    checks, methods, extra, external, timers = {}, [], defaultdict(dict), {}, defaultdict(dict)

    def identifier(x):
        return tuple(x.get(k) for k in KEYS[kind])

    for x in records:
        cell = identifier(x)
        if x["kind"] in ("check", "capture_check"):
            phase = x.get("phase")
            if kind == "rank_local":
                phase = "published" if x["kind"] == "check" else "merged"
            key = (cell, phase, x["arm"])
            assert key not in checks, key
            checks[key] = check(kind, x)
        elif x["kind"] == "reference":
            external[cell, x["arm"]] = x["strict"]
        elif x["kind"] == "placement":
            extra[cell].update({k: x[k] for k in ("hits", "late", "position_mean", "row", "bi", "br",
                                               "any_tiles", "any_steps", "any_full_steps")})
        elif x["kind"] == "dispatch":
            extra[cell].update({k: x[k] for k in ("cuda_blocks_m", "k_splits", "n_chunks", "triton_config")})
        elif x["kind"] == "time":
            methods.append(x)
        elif x["kind"] == "timer" and kind in ("group", "rank_local"):
            name = "ms" if kind == "group" else "us"
            timers[cell][x["arm"]] = x[name][0]*(1000 if name == "ms" else 1)
            if len(timers[cell]) == 2:
                methods.append(dict(x, phase="published", prep=None,
                                    samples={k: [v] for k, v in timers[cell].items()}))
    for (cell, phase, arm), row in checks.items():
        row.update({k: v for k, v in zip(KEYS[kind], cell)})
        row.update(run=records[1]["run"], phase=phase, arm=arm)
        if (cell, arm) in external:
            row["ref_ok"] = int(external[cell, arm])
            row["valid"] *= row["ref_ok"]
    results = []
    for x in methods:
        cell = identifier(x)
        phase = x["phase"]
        lookup = ("public" if kind == "group" and phase == "published" else
                  "graph_with_clear" if phase == "separate_reset" else phase)
        if kind in ("group", "logic"):
            lookup = None if kind == "group" else "reduce"
        shared = {k: x.get(k) for k in AXES[kind]}
        shared.update(extra.get(cell, {}))
        unpaired = phase in ("pr_timer", "published")
        samples = x["samples"]
        if not unpaired:
            assert len(x["order"]) == 31 and all(sorted(z) == sorted(samples) for z in x["order"])
        for ref, arm in arm_pairs(samples, kind):
            a, b = samples[ref], samples[arm]
            ctrl = checks[cell, lookup, ref]
            tst = checks[cell, lookup, arm]
            result = dict(**shared, run=x["run"], phase=phase, prep=x.get("prep"),
                          baseline=ref, arm=arm, valid=ctrl["valid"]*tst["valid"],
                          exact=ctrl["exact"]*tst["exact"], matched=int(not unpaired),
                          n_old=len(a), n_new=len(b))
            if unpaired:
                old, new = st.median(a), st.median(b)
                result.update(old_us=old, new_us=new, ratio=new/old, delta=new-old)
            else:
                result.update(**pair(a, b))
            results.append(result)
    return results, list(checks.values())


def combine(kind, rows):
    keys = (*KEYS[kind], "phase", "prep", "baseline", "arm")
    seen = 0
    for _, measures in by(rows, keys).items():
        a, b, c = sorted(measures, key=lambda x: x["run"])
        assert (a["run"], b["run"], c["run"]) == (0, 1, 2)
        if a["baseline"] == "old" and a["arm"] == "new":
            seen += 1
        row = {k: v for k, v in a.items() if k not in
               ("run", "n_old", "n_new", "old_us", "new_us", "ratio", "delta", "lo", "hi",
                "delta_lo", "delta_hi")}
        row.update(valid=min(x["valid"] for x in measures), exact=min(x["exact"] for x in measures),
                   old_us=st.median(x["old_us"] for x in measures),
                   new_us=st.median(x["new_us"] for x in measures),
                   delta=st.median(x["delta"] for x in measures),
                   ratio=st.median(x["ratio"] for x in measures),
                   min_ratio=min(x["ratio"] for x in measures),
                   max_ratio=max(x["ratio"] for x in measures))
        if a["matched"]:
            row.update(low=min(x["lo"] for x in measures), high=max(x["hi"] for x in measures),
                       lower=min(b["lo"], c["lo"]), upper=max(b["hi"], c["hi"]),
                       harmed=int(b["valid"] and c["valid"] and min(b["lo"],c["lo"])>1.2),
                       gain=int(b["valid"] and c["valid"] and max(b["hi"],c["hi"])<1/1.1))
        for x in measures:
            row[f'ratio{x["run"]}'] = x["ratio"]
        yield row
    if kind in EXPECTED:
        assert seen == EXPECTED[kind], (kind, seen, EXPECTED[kind])


def gates(kind, rows):
    if kind not in ("air", "group", "rank_local"):
        return
    chosen = [x for x in rows if x["arm"]=="new" and x["baseline"]=="old"]
    if kind == "air":
        chosen = [x for x in chosen if x["study"] == "bridge"]
    if kind == "group":
        chosen = [x for x in chosen if x["boundary"] is None]
    keys = ["phase", "prep", "run"]
    if kind == "air":
        keys.append("distribution")
    for group, valid in by(chosen, keys).items():
        if kind == "air":
            admitted = [x for x in valid if x["documented"]]
            assert len(admitted)==8 and len(valid)==12
            compare = [("table", admitted)]
        elif kind == "group":
            assert len(valid) == 7
            compare = [("git", valid)]
        else:
            compare = [("ci", [x for x in valid if x["ci"]]), ("full", valid)]
        for policy, selected in compare:
            outside = [v for v in valid if v not in selected]
            gain = 1/st.geometric_mean(x["ratio"] for x in selected)
            worst = max(x["ratio"] for x in selected)
            yield dict(**dict(zip(keys, group)), subset=policy, n=len(selected),
                       dev_valid=all(x["valid"] for x in selected), gain=gain, worst=worst,
                       pass_gate=int(gain >= 1.10 and worst <= 1.2 and all(x["valid"] for x in selected)),
                       external=len(outside), external_valid=sum(x["valid"] for x in outside),
                       external_max=max((v["ratio"] for v in outside), default=None),
                       alarm_count=sum(v["ratio"]>1.2 and v["valid"] for v in outside))


def report(kind, root=RESULTS, dest=ROOT):
    values, checks = [], []
    files = sorted((root/kind).glob("grid-*.jsonl.gz" if kind=="rank_local" else "*.jsonl.gz"))
    for path in files:
        rows, verified = extract(kind, data(path))
        values.extend(rows)
        checks.extend(verified)
    assert files
    table = list(combine(kind, values))
    endpoints = list(gates(kind, values))
    for stem, rows in [("runs", values), ("checks", checks), ("summary", table), ("gates", endpoints)]:
        if rows:
            write_csv(dest/f"{kind}_mechanism_{stem}.csv", rows)
    print(kind, len(files), "files,", len(values), "contrasts,", len(checks),
          "checks,", sum(not c["valid"] for c in checks), "invalid")
    return table, checks, endpoints


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=RESULTS)
    p.add_argument("--dest", type=Path, default=ROOT)
    p.add_argument("--study", nargs="+", choices=AXES, default=tuple(AXES))
    args = p.parse_args()
    for study in args.study:
        report(study, args.root, args.dest)
