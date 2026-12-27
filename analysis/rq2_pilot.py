"""Exploratory reanalysis of archived A100 timings. No GPU or checkout change.

Run from this repo with NumPy and Git object e27733e available:
    python3 analysis/rq2_pilot.py > analysis/rq2_pilot.csv

IDs and workload labels come from the pilot matrix and extension based on
IBM SWE-KERNEL-BENCH v0.1.1 (CC BY 4.0), see experiments/pilot/EXTERNAL.md
at the pinned revision. This table selects pairs and computes new contrasts.
These are candidate contrasts chosen by name after the first study. They are
not verified single-variable interventions or a random sample of changes.
"""
import csv
import gzip
import json
import subprocess
import sys
from collections import Counter
from functools import lru_cache

import numpy as np


REV = "e27733eec9ab8875d3c12180b8d93f302f4c056c"
# PR, factor, changed field, index A, index B, archived measurement series.
# At most one contrast per PR and factor. Never pair across series or runs.
PAIRS = [
    (1112, "shape", "channels", 0, 3, "external"),
    (169, "shape", "width", 0, 4, "external"),
    (384, "shape", "tokens", 4, 7, "external"),
    (618, "shape", "BT_forward", 0, 4, "external"),
    (673, "shape", "width_no_beta", 16, 31, "external"),
    (731, "shape", "rows", 0, 2, "external"),
    (2894, "shape", "experts", 0, 4, "external"),
    (16397, "shape", "rows", 0, 6, "external"),
    (26818, "shape", "batch", 3, 15, "external"),
    (14431, "shape", "head_size", 4, 2, "external"),
    (16828, "shape", "head_size", 1, 3, "extension"),
    (20308, "shape", "prefill_length", 0, 5, "external"),
    (22375, "shape", "tokens", 0, 2, "external"),
    (26207, "shape", "rows", 0, 5, "external"),
    (29210, "shape", "requests", 4, 6, "external"),
    (29345, "shape", "tokens_q", 0, 6, "external"),
    (44340, "shape", "ids", 9, 0, "external"),
    (8248, "shape", "columns", 0, 2, "external"),
    (673, "mode", "beta", 16, 0, "external"),
    (16397, "mode", "gate_post", 8, 11, "external"),
    (14431, "mode", "alibi", 2, 9, "external"),
    (16828, "mode", "mixed_to_decode", 4, 8, "external"),
    (29210, "mode", "mixed_to_greedy", 1, 2, "external"),
    (14930, "data", "mismatch_position", 2, 4, "extension"),
    (44340, "representation", "quantization_scope", 0, 4, "external"),
    (8248, "representation", "quantization_group_size", 4, 2, "external"),
    (36596, "representation", "stride", 0, 3, "extension"),
]


def archive(path):
    return subprocess.check_output(["git", "show", f"{REV}:experiments/pilot/{path}"])


def rows(path):
    return csv.DictReader(archive(path).decode().splitlines())


@lru_cache(None)
def trials(pr, series, run):
    prefix = "add-" if series == "extension" else ""
    raw = archive(f"results/{series}/{prefix}{pr}-{run}.jsonl.gz")
    data = {}
    for t in map(json.loads, gzip.decompress(raw).splitlines()):
        if t["kind"] == "time":
            assert int(t["entry"].split("/")[1]) == pr and t["run"] == run
            assert t["index"] not in data
            data[t["index"]] = t
    return data


def contrast(a, b, base, rng):
    """Resample paired timings within each workload independently of the other."""
    def sample(t):
        assert t["valid"]["target"] and (base == "direct" or t["valid"][base])
        old, new = (np.array(t["samples"][k]) for k in (base, "target"))
        assert old.shape == new.shape and min(old.min(), new.min()) > 0
        values = np.array([old, new, new / old])
        idx = rng.integers(len(old), size=(10000, len(old)))
        return np.median(values, axis=1), np.median(values[:, idx], axis=2)

    va, sa = sample(a)
    vb, sb = sample(b)
    points = [va[2], vb[2], *(vb / va)]
    draws = [sa[2], sb[2], *(sb / sa)]
    return {k: (p, *np.quantile(d, [.025, .975])) for k, p, d in
            zip(("r_a", "r_b", "old_ba", "new_ba", "interaction"), points, draws)}


def label(values, regression=False):
    lower = 1 / 1.10
    upper = 1.20 if regression else 1.10
    if all(lo > upper for _, lo, hi in values):
        return "regression" if regression else "up"
    if all(hi <= lower if regression else hi < lower for _, lo, hi in values):
        return "gain" if regression else "down"
    if all(lo >= lower and hi <= upper for _, lo, hi in values):
        return "inside"
    return "uncertain"


def analyze():
    coverage = {r["entry"]: r for r in rows("results/external_coverage.csv")}
    short = {r["entry"]: r for r in rows("results/extension_tests.csv")
             if r["group"] == "short" and r["mode"] == "preferred"
             and r["development"] == "True"}
    seen = set()
    for pr, factor, field, i, j, series in PAIRS:
        a, b = (trials(pr, series, 1)[idx] for idx in (i, j))
        entry = a["entry"]
        assert (entry, factor) not in seen and entry == b["entry"]
        seen.add((entry, factor))
        if entry in coverage:
            assert coverage[entry]["admit"] == "True"
            base = coverage[entry]["baseline"]
            cohort = "six"
        else:
            assert short[entry]["valid"] == "True" and float(short[entry]["screen"]) <= 1 / 1.10
            base = short[entry]["baseline"]
            cohort = "short"
        out = dict(entry=entry, cohort=cohort, series=series, baseline=base, factor=factor,
                   field=field, workload_a=a["workload"], workload_b=b["workload"])
        stats = []
        for run in (1, 2):
            t = trials(pr, series, run)
            assert all(t[k]["entry"] == entry and t[k]["workload"] == w["workload"]
                       for k, w in ((i, a), (j, b)))
            rng = np.random.default_rng([4129, pr, i, j, run])
            stats.append(contrast(t[i], t[j], base, rng))
        for k in stats[0]:
            out[k] = label([s[k] for s in stats], k in ("r_a", "r_b"))
            for run, s in enumerate(stats, 1):
                for suffix, value in zip(("median", "lo", "hi"), s[k]):
                    out[f"{k}_{run}_{suffix}"] = f"{value:.8g}"
        out["reversal"] = {out["r_a"], out["r_b"]} == {"gain", "regression"}
        yield out


if __name__ == "__main__":
    results = list(analyze())
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    for f in dict.fromkeys(r["factor"] for r in results):
        group = [r for r in results if r["factor"] == f]
        absolute = sum(any(r[k] in ("up", "down") for k in ("old_ba", "new_ba")) for r in group)
        print(f, len(group), "absolute", absolute, "interaction",
              Counter(r["interaction"] for r in group), "reversal",
              sum(r["reversal"] for r in group), file=sys.stderr)
