"""Numerical and timing coverage for whole-tensor and axis-wise functional grids."""
from collections import Counter

import numpy as np

from .build import RESULTS, HERE
from .design import read
from .functional_design import FILES, NAMES, TOTALS, grid
from .graph_report import ROOT, by
from .stats import bound, data, pair, write_csv


def jobs():
    out = {int(r["pr"]): r for r in read(HERE/"functional_jobs.csv")}
    for pr, job in out.items():
        assert job["mark"] == NAMES[pr]
        assert int(job["passed"]) == sum(1 for x in grid(pr)
                                         if not x["quick"] and x["entry"] == job["mark"])
        assert FILES[pr]["tests/test_"+NAMES[pr]+".py"] == job["test_blob"]
        assert FILES[pr]["tests/accuracy_utils.py"] == job["grid_blob"]
        assert int(job["collected"]) == int(job["selected"]) + int(job["deselected"])
    assert set(out) == {12858, 12859}
    return out


def runs(root, pr, run):
    records = data(root/"functional"/f"{pr}-{run}.jsonl.gz")
    config, = [r for r in records if r["kind"] == "config"]
    assert config["run"] == run and config["pr"] == pr and not config["smoke"]
    assert config["tests"] == FILES[pr]
    groups = by([r for r in records if r["kind"] in ("time", "check", "setup")], ("index",))
    assert len(groups) == TOTALS[pr]
    for case in grid(pr):
        lines = groups[case["index"],]
        assert all(all(y[k] == v for k, v in case.items()) for y in lines)
        assert Counter(x["kind"] for x in lines) == {"time": 2, "check": 3, "setup": 3}
        check = {r["arm"]: int(r["passed"]) for r in lines if r["kind"] == "check"}
        times = {r["prep"]: r for r in lines if r["kind"] == "time"}
        assert sorted(check) == ["aa", "new", "old"] and sorted(times) == ["evict", "repeat"]
        for prep in ("evict", "repeat"):
            row = times[prep]
            assert row["valid"] == all(check.values())
            assert len(row["order"]) == 31 and all(sorted(p) == sorted(check) for p in row["order"])
            samples = row["samples"]
            assert all(len(v) == 31 for v in samples.values())
            aa = pair(samples["old"], samples["aa"])
            ok = int(1/1.05 <= aa["ratio"] <= 1.05 or abs(aa["delta"]) < 2)
            lo = bound(np.array(samples["new"])/samples["old"], 4*sum(TOTALS.values()))
            yield dict(pr=pr, run=run, **case, prep=prep, valid=int(row["valid"]),
                       parent_ok=check["old"], merged_ok=check["new"], aa_ok=check["aa"],
                       aa_ratio=aa["ratio"], aa_delta=aa["delta"], stable_aa=ok,
                       family_lo=lo, wall_s=row["wall_s"],
                       **pair(samples["old"], samples["new"]))


def cells(records, logs):
    for _, runs_ in by(records, ("pr", "index", "prep")).items():
        r, s, t = sorted(runs_, key=lambda x: x["run"])
        assert [r["run"], s["run"], t["run"]] == [0, 1, 2]
        y = {k: r[k] for k in ("pr", *grid(r["pr"])[0], "prep")}
        valid = all(v["valid"] for v in runs_)
        lower = min(s["lo"], t["lo"])
        material = (s["stable_aa"] and t["stable_aa"] and min(s["delta"], t["delta"]) >= 2)
        harm = valid and lower > 1.20
        job = logs.get(r["pr"], {})
        y.update(log_mark=int(r["entry"] == job.get("mark") and not r["quick"]) if job else None,
                 valid=int(valid), alert=int(r["ratio"] > 1.20),
                 harm=int(harm), material=int(harm and material),
                 strict=int(harm and material and min(s["family_lo"], t["family_lo"]) > 1.20),
                 gain=int(valid and max(s["hi"], t["hi"]) < 1/1.10),
                 located=int(harm and r["ratio"] > 1.20), lower=lower)
        for k in ("parent_ok", "merged_ok", "stable_aa"):
            y[k] = min(v[k] for v in runs_)
        for k in ("ratio", "delta", "old_us", "new_us", "family_lo", "aa_ratio", "lo", "hi"):
            y[k] = (s[k]+t[k])/2
            for j, v in enumerate((r, s, t)):
                y[k+str(j)] = v[k]
        yield y


def summary(rows):
    keys = ("pr", "entry", "log_mark", "quick", "prep")
    for key, group in by(rows, keys).items():
        y = dict(zip(keys, key))
        y.update(cases=len(group))
        for field in ("valid", "parent_ok", "merged_ok", "alert", "harm", "material", "strict",
                      "located", "gain"):
            y[field] = sum(r[field] for r in group)
        passed = [r for r in group if r["valid"]]
        y["worst"] = max((r["ratio"] for r in passed), default=None)
        y["max_gap"] = max((r["delta"] for r in passed), default=None)
        yield y


def main(root=RESULTS, dest=ROOT):
    logs = jobs()
    results = [x for pr in TOTALS for run in range(3) for x in runs(root, pr, run)]
    pooled = list(cells(results, logs))
    assert len(pooled) == 2*sum(TOTALS.values())
    summed = list(summary(pooled))
    for name, rows in [("runs", results), ("cells", pooled), ("summary", summed)]:
        write_csv(dest/f"functional_{name}.csv", rows)
    for x in summed:
        if x["prep"] == "evict":
            print(x["pr"], x["entry"], "quick" if x["quick"] else "full",
                  x["cases"], x["valid"], x["harm"], x["strict"])


if __name__ == "__main__":
    main()
