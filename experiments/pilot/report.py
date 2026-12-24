"""Recompute descriptive pilot tables from paired samples, without a GPU."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .assets import MODELS, REV

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DRAW = 10000


def save(file, rows):
    def display(v):
        if not isinstance(v, (float, np.floating)):
            return v
        # A small nonzero numerical error must not be printed as an exact zero.
        return float(f"{v:.8g}") if 0 < abs(v) < 1e-3 else round(float(v), 7)

    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: display(v) for k, v in row.items()})


def read(path):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    assert rows[0]["kind"] == "env" and rows[-1]["kind"] == "done", path
    for r in rows:
        if r["kind"] != "time":
            continue
        assert all(set(block) == set(r["samples"]) for block in r["order"]), path
        for arm, x in r["samples"].items():
            assert len(x) == len(r["order"]) and min(x) > 0 and np.isfinite(x).all(), (path, arm)
            assert all(b.count(arm) == 1 for b in r["order"])
    return rows


def ratio(y, x):
    """Point estimate and percentile interval for a median paired ratio."""
    pairs = np.asarray(y) / np.asarray(x)
    assert pairs.ndim == 1 and len(pairs) >= 2
    indices = np.random.default_rng(4129).integers(0, len(pairs), (DRAW, len(pairs)))
    low, high = np.quantile(np.median(pairs[indices], axis=1), [.025, .975])
    return np.median(pairs), low, high


def experiment(path):
    if path.parent.name in ("external", "extension", "budget", "fixed"):
        return path.parent.name
    groups = {
        "diagnostics": ("diagnose", "pad_probe", "awq_", "tokens_", "ao_"),
        "group_norm": ("group", "vision", "shapes", "special_"),
        "paged_attention": ("paged", "decode", "kv"),
        "model_selection": ("qwen", "tiny", "locality", "fp16_", "rounding"),
        "compiler": ("reductions", "stores", "ln", "versions", "scan", "edges", "runtime_", "scoring"),
        "suite": ("legacy", "linear", "scaled"),
        "training": ("training", "gradient", "attention"),
    }
    name, = (label for label, prefixes in groups.items() if path.name.startswith(prefixes))
    return name


def runs_summary(files):
    for p in files:
        rows = read(p)
        t = [r for r in rows if r["kind"] == "time"]
        hw = [r["hw"] for r in t if "hw" in r] or [r["hw"] for r in rows if "hw" in r]
        yield dict(file=p.name, experiment=experiment(p), elapsed_s=rows[-1]["s"], records=len(t),
                   intervals=sum(len(x["order"])*len(x["samples"]) for x in t),
                   peak_gib=max(max(r.get("peak", 0), r.get("allocated", 0)) for r in rows)/1024**3,
                   min_sm=min(h["sm"] for h in hw), max_sm=max(h["sm"] for h in hw),
                   min_mem=min(h["mem"] for h in hw), max_mem=max(h["mem"] for h in hw),
                   max_temp=max(h["temp"] for h in hw), max_watts=max(h["watts"] for h in hw),
                   other_process_samples=sum(h["other"] > 0 for h in hw))


def accounting(folder):
    rows = list(runs_summary(sorted(folder.rglob("*.jsonl.gz"))))
    save(folder / "runs.csv", rows)
    by_stage = defaultdict(list)
    for row in rows:
        by_stage[row["experiment"]].append(row)
    summary = []
    for stage, group in sorted(by_stage.items()):
        summed = {key: sum(r[key] for r in group) for key in ("elapsed_s", "records", "intervals")}
        summary.append(dict(experiment=stage, processes=len(group), **summed))
    save(folder / "cost_by_stage.csv", summary)


def controls(folder):
    data = []
    for task in ("reductions", "linear", "scaled", "legacy", "stores", "ln", "versions"):
        for i in range(2):
            p = folder / f"{task}{i}.jsonl.gz"
            if not p.exists():
                continue
            checks, traces = {}, {}
            for r in read(p):
                if r["kind"] == "check":
                    checks[r["arm"]] = r
                if r["kind"] == "launches":
                    traces[(r["m"], r["arm"])] = r["count"]
                if r["kind"] != "time":
                    continue
                x = r["samples"]
                baseline = dict(reductions="library", linear="paper_ref", scaled="paper_ref", legacy="torch",
                                stores="lanes1", ln="library", versions="library")[task]
                for arm in sorted(x):
                    med, lo, hi = ratio(x[arm], x[baseline])
                    check = checks.get(arm, {})
                    data.append(dict(task=task, run=i, op=r["op"], m=r["m"], k=r.get("k"),
                                     n=r["n"], phase=r["phase"], arm=arm,
                                     us=np.median(x[arm]), baseline=baseline,
                                     relative=med, lo=lo, hi=hi,
                                     **{k: check.get(k) for k in ("strict", "loose", "finite", "nonfinite", "max_abs",
                                                                 "rel_l2", "fail_fraction", "historical",
                                                                 "strict_fail", "loose_fail", "setup_s")},
                                     **check.get("resources", {})))
            if traces:
                for row in data:
                    if row["task"] == task and row["run"] == i:
                        if task == "linear" and row["m"] == 2048:
                            # The profiler reported zero activities even for
                            # known launches. See the independent driver census.
                            row["count_source"] = "profiler incomplete"
                            continue
                        row["count_source"] = "CUDA graph nodes" if task == "scaled" else "profiler"
                        row["gpu_events"] = traces.get((row["m"], row["arm"]))
    if data:
        save(folder / "controls.csv", data)


def stats(rows):
    return {arm: np.array([np.median(r["samples"][arm]) for r in rows])
            for arm in rows[0]["samples"]}


def model_tables(folder):
    outcomes, selections, measurements, correctness = [], [], [], []
    all_ids = {}
    for model, (_, rev, lengths) in MODELS.items():
        for i in range(2):
            p = folder / f"{model}{i}.jsonl.gz"
            if not p.exists():
                continue
            rows = read(p)
            info = rows[1]
            assert info["revision"] == rev and info["external"] == REV and not info["smoke"]
            docs = info["docs"]
            assert len(set(docs)) == 24 and all_ids.setdefault(i, docs) == docs
            if 1-i in all_ids:
                assert set(docs).isdisjoint(all_ids[1-i])
            for site in ("swiglu", "gather"):
                for m in lengths:
                    records = [r for r in rows[2:-1] if r.get("site") == site and r["tokens"] == m]
                    labels = dict(model=model, run=i, site=site, tokens=m)
                    arms = records[0]["arms"]
                    assert records[-1]["kind"] == "end_site"
                    choices = {r["phase"]: r for r in records if r["kind"] == "choice"}
                    assert {"random", "replay", "module"} <= choices.keys()
                    tests, checks, details = defaultdict(list), defaultdict(list), defaultdict(list)
                    for r in records:
                        if r["kind"] == "time":
                            tests[r["phase"]].append(r)
                        if r["kind"] == "ids":
                            details[r["phase"]].append(r["unique"])
                        if r["kind"] == "check":
                            split = "select" if r["request"] in docs[:8] else "test"
                            checks[split, r["phase"], r["arm"]].append(r)
                    if site == "gather":
                        assert details["permuted"] == details["replay"]
                    eligible, valid = set(arms), set(arms)
                    for (split, level, arm), items in checks.items():
                        assert len(items) == (8 if split == "select" else 16)
                        ok = all(r["ok"] for r in items)
                        if not ok:
                            (eligible if split == "select" else valid).discard(arm)
                        correctness.append(dict(**labels, split=split, phase=level, arm=arm, ok=ok,
                                                n=len(items), exact=sum(r["exact"] for r in items),
                                                strict=sum(r["strict"] for r in items),
                                                max_abs=max(r["max_abs"] or 0 for r in items),
                                                rel_l2=max(r["rel_l2"] or 0 for r in items),
                                                top1=sum(r["top1"] for r in items)
                                                if level == "full" else None))
                    for phase, ts in tests.items():
                        test = phase in ("full", "test_module")
                        assert [r["request"] for r in ts] == (docs[8:] if test else docs[:8])
                        if test:
                            assert min(r["s"] for r in ts) > max(r["s"] for r in choices.values())
                        values = stats(ts)
                        for arm, x in values.items():
                            med, lo, hi = ratio(x, values["inc"])
                            measurements.append(dict(**labels, phase=phase, arm=arm,
                                                     us=np.median(x), relative=med, lo=lo, hi=hi,
                                                     unique=np.median(details[phase.removesuffix("_evict")])
                                                     if details[phase.removesuffix("_evict")] else None))
                            if not test and arm in eligible:
                                assert np.isclose(np.median(x), choices[phase]["scores"][arm])
                    full = stats(tests["full"])
                    local = stats(tests["test_module"])
                    medians = {a: np.median(full[a]) for a in arms if a in eligible & valid}
                    oracle = min(medians, key=medians.get)
                    aa, aa_lo, aa_hi = ratio(full["aa"], full["inc"])
                    for a in arms:
                        med, lo, hi = ratio(full[a], full["inc"])
                        lm, ll, lh = ratio(local[a], local["inc"])
                        outcomes.append(dict(**labels, arm=a, eligible=a in eligible,
                                             held_ok=a in valid, full_us=np.median(full[a]),
                                             relative=med, lo=lo, hi=hi, module_us=np.median(local[a]),
                                             module_ratio=lm, module_lo=ll, module_hi=lh,
                                             aa=aa, aa_lo=aa_lo, aa_hi=aa_hi))
                    for phase, c in choices.items():
                        a = c["best"]
                        assert set(c["scores"]) == eligible and min(c["scores"], key=c["scores"].get) == a
                        assert c["admit"] == (a if c["scores"]["inc"] >= c["scores"][a]*1.1 else "inc")
                        med, lo, hi = ratio(full[a], full["inc"])
                        lm, ll, lh = ratio(local[a], local["inc"])
                        selections.append(dict(**labels, phase=phase, pick=a, threshold_pick=c["admit"],
                                               selection_gain=c["scores"]["inc"]/c["scores"][a],
                                               held_ok=a in valid, full_best=oracle,
                                               regret=medians[a]/medians[oracle]-1 if a in valid else None,
                                               relative=med, lo=lo, hi=hi, module_ratio=lm,
                                               module_lo=ll, module_hi=lh, aa=aa, aa_lo=aa_lo, aa_hi=aa_hi,
                                               cost_s=sum(r["wall_s"] for r in tests[phase])))
    if selections:
        save(folder / "choices.csv", selections)
        save(folder / "model_arms.csv", outcomes)
        save(folder / "measurements.csv", measurements)
        save(folder / "correctness.csv", correctness)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    root = cli.parse_args().out
    controls(root)
    model_tables(root)
    accounting(root)
