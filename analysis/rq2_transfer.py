"""Audit what a pre-call signature can distinguish. Uses only the standard library.

    python3 analysis/rq2_transfer.py
    python3 analysis/rq2_transfer.py --input calls.csv --levels shape layout options mode

Input: one row per distinct workload, not per timing sample. Required columns:
pr,workload,dev (0/1),screen,lo1,hi1,lo2,hi2 plus the pre-call fields in
--levels, which are added cumulatively. Ratios are new/old. Supply only valid
comparisons with a single fixed baseline and one admitted dev point per PR.
Do not use identifiers, generated case labels or post-launch features as keys.
Without a file, use archived geometry proxies from the old pilot for a dry run.
See e27733e:experiments/pilot/EXTERNAL.md for attribution of the original
IBM SWE-KERNEL-BENCH v0.1.1 task metadata (CC BY 4.0).
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from statistics import mean


REV = "e27733eec9ab8875d3c12180b8d93f302f4c056c"


def signature(arguments, mode):
    """Capture an eager PyTorch call outside its timing region, without reading tensor data.

    Pass the canonical public arguments (including any keyword arguments) before
    either implementation adapts them. Omit harness IDs, seeds and pointer scalars.
    Recheck the signature across trials. Split or flag inconsistent profiles.
    A caller using CUDA graphs must pass the tested mode explicitly.
    """
    import torch

    if mode not in ("direct", "graph"):
        raise ValueError("Record direct and graph calls separately")
    shapes, layouts, options = [], [], []

    def visit(value, path):
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or value.device.type == "meta":
                raise ValueError("Only materialized strided tensors are supported")
            shapes.append([path, list(value.shape)])
            layouts.append([path, str(value.dtype), list(value.stride()), value.data_ptr() % 16])
        elif isinstance(value, (tuple, list)):
            for idx, item in enumerate(value):
                visit(item, path + [idx])
        elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
            for key in sorted(value):
                visit(value[key], path + [key])
        elif value is None or type(value) in (bool, int, float, str):
            options.append([path, value])
        elif isinstance(value, (torch.dtype, torch.device)):
            options.append([path, type(value).__name__, str(value)])
        else:
            raise TypeError(f"Unsupported argument type at {path}: {type(value).__name__}")

    visit(arguments, [])
    if not shapes:
        raise ValueError("Expected at least one input tensor")
    return dict(shape=json.dumps(shapes), layout=json.dumps(layouts),
                options=json.dumps(options, allow_nan=False), mode=mode)


def archive(path):
    raw = subprocess.check_output(["git", "show", f"{REV}:experiments/pilot/{path}"])
    return csv.DictReader(raw.decode().splitlines())


def pilot():
    bases = {r["entry"]: r["baseline"] for r in archive("results/external_coverage.csv")
             if r["admit"] == "True"}
    times = {(r["entry"], r["index"], r["run"]): r
             for r in archive("results/external_timings.csv")
             if bases.get(r["entry"]) == r["baseline"] and r["valid"] == "True"}
    for w in archive("matrix.csv"):
        pr = w["entry"]
        if pr not in bases:
            continue
        s, a, b = [times[pr, w["index"], run] for run in ("0", "1", "2")]
        assert all(r["workload"] == w["name"] for r in (s, a, b))
        yield dict(pr=pr, workload=w["name"], dev=str(int(w["size_rank"] == "0")),
                   screen=s["relative"], lo1=a["lo"], hi1=a["hi"], lo2=b["lo"], hi2=b["hi"],
                   rows=w["rows"], span=w["span"])


def prepare(records, fields):
    prs = defaultdict(list)
    seen = set()
    for row in records:
        item = row["pr"], row["workload"]
        if item in seen or row["dev"] not in ("0", "1") or not all(item):
            raise ValueError(f"Duplicate workload or malformed record: {item}")
        seen.add(item)
        if any(not row[k] for k in fields):
            raise ValueError(f"Missing signature field: {item}")
        screen, l1, h1, l2, h2 = [float(row[k]) for k in ("screen", "lo1", "hi1", "lo2", "hi2")]
        if not (0 < l1 <= h1 < math.inf and 0 < l2 <= h2 < math.inf and 0 < screen < math.inf):
            raise ValueError(f"Invalid ratios: {item}")
        label = "gain" if max(h1, h2) <= 1 / 1.10 else "harm" if min(l1, l2) > 1.20 else "other"
        prs[row["pr"]].append((tuple(row[k] for k in fields), screen, label, row["dev"] == "1"))
    for pr, cases in prs.items():
        dev = [s for _, s, _, is_dev in cases if is_dev]
        if len(dev) != 1 or dev[0] > 1 / 1.10:
            raise ValueError(f"Expected one admitted dev point: {pr}")
    return prs


def audit(cases, depth):
    """In-sample upper bound for known gains with zero known harms accepted."""
    cells = defaultdict(Counter)
    for key, _, label, _ in cases:
        cells[key[:depth]][label] += 1
    groups = list(cells.values())
    return dict(cases=len(cases), gains=sum(c["gain"] for c in groups),
                harms=sum(c["harm"] for c in groups),
                repeated_cells=sum(c.total() > 1 for c in groups),
                repeated_cases=sum(c.total() for c in groups if c.total() > 1),
                repeated_harms=sum(c["harm"] for c in groups if c.total() > 1),
                conflicts=sum(c["harm"] > 0 and c["gain"] > 0 for c in groups),
                forced_lost_gains=sum(c["gain"] for c in groups if c["harm"] > 0))


def miss(n, marked, draws):
    """Probability a uniform sample without replacement misses all marked slots."""
    return math.comb(n - marked, draws) / math.comb(n, draws)


def replay(cases, depth, budget, unseen):
    """Exact mean over calibration subsets, conditioning on each held-out test.

    The placebo fixes the admitted dev case and uniformly permutes the non-dev
    signature keys within the PR, preserving all cell sizes and nested levels.
    No screen or label from a test case participates in its own decision.
    """
    dev, = [r for r in cases if r[3]]
    others = [r for r in cases if not r[3]]
    n = len(others)
    if not 0 <= budget < n:
        raise ValueError("Need at least one non-development test case after calibration")
    anchor = dev[0][:depth]
    slots = Counter(key[:depth] for key, _, _, _ in others)
    alarms = Counter(key[:depth] for key, screen, _, _ in others if screen > 1.20)
    harms = sum(label == "harm" for _, _, label, _ in others)
    counts = Counter()
    if dev[2] == "gain":
        counts["random_lost"] += 1 - miss(n, harms, slots[anchor])
    # Given the test slot, t of the k probes share its key. In the placebo
    # those t slots form a uniform sample from the n-1 remaining non-dev cases.
    patterns = Counter((size - 1, key == anchor) for key, size in slots.items())
    random_new = {}
    for flagged in {s > 1.20 for _, s, _, _ in others}:
        n_alarms = alarms.total() - flagged
        p = 0.0
        for (peers, has_dev), multiplicity in patterns.items():
            weight = (peers + 1) * multiplicity / n
            for t in range(min(budget, peers) + 1):
                if not t and not has_dev and unseen == "old":
                    continue
                ways = math.comb(peers, t) * math.comb(n - 1 - peers, budget - t)
                p += weight * ways / math.comb(n - 1, budget) * miss(n - 1, n_alarms, t)
        random_new[flagged] = p
    for key, screen, label, _ in others:
        k = key[:depth]
        unmatched = 0 if k == anchor else miss(n - 1, slots[k] - 1, budget)
        flagged = screen > 1.20
        allowed = miss(n - 1, alarms[k] - flagged, budget)
        use_new = allowed - (unmatched if unseen == "old" else 0)
        counts.update(["test", label])
        counts["covered"] += 1 - unmatched
        if label == "gain":
            counts["retained"] += use_new
            counts["random_retained"] += random_new[flagged]
            for (peers, has_dev), multiplicity in patterns.items():
                clear = 0 if has_dev and dev[2] == "harm" else miss(n - 1, harms, peers)
                counts["random_lost"] += (peers + 1) * multiplicity / n * (1 - clear)
        if label == "harm":
            counts["avoided"] += 1 - use_new
            counts["random_avoided"] += 1 - random_new[flagged]
    return counts


def summary(prs, fields, budget):
    for d in range(len(fields) + 1):
        name = "+".join(["pr", *fields[:d]])
        stats = [audit(cases, d) for cases in prs.values()]
        total = {k: sum(row[k] for row in stats) for k in stats[0]}
        total["repeated_prs"] = sum(row["repeated_cells"] > 0 for row in stats)
        total["conflict_prs"] = sum(row["conflicts"] > 0 for row in stats)
        for unseen in ("old", "new"):
            data = [replay(cases, d, budget, unseen) for cases in prs.values()]
            out = dict(signature=name, prs=len(prs), **total, extra=budget, unseen=unseen)
            out["random_forced_lost"] = round(sum(x["random_lost"] for x in data), 6)
            for metric, n, denom in (("coverage", "covered", "test"),
                                     ("gain_retention", "retained", "gain"),
                                     ("harm_avoidance", "avoided", "harm"),
                                     ("random_gain_retention", "random_retained", "gain"),
                                     ("random_harm_avoidance", "random_avoided", "harm")):
                rates = [x[n] / x[denom] for x in data if x[denom]]
                out[metric + "_prs"] = len(rates)
                out[metric] = round(mean(rates), 6) if rates else ""
            yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="CSV of valid workloads with pre-call metadata")
    parser.add_argument("--levels", nargs="+", help="cumulative signature fields")
    parser.add_argument("--budget", type=int, default=2, help="additional calibration inputs")
    args = parser.parse_args()
    if bool(args.input) != bool(args.levels):
        parser.error("--input and --levels must be supplied together")
    fields = args.levels or ["rows", "span"]
    if set(fields).intersection({"pr", "workload", "dev", "screen", "lo1", "lo2", "hi1", "hi2"}):
        parser.error("levels must use pre-call features only")
    if args.input:
        with open(args.input, encoding="utf-8-sig", newline="") as f:
            prs = prepare(csv.DictReader(f), fields)
    else:
        prs = prepare(pilot(), fields)
    if not prs:
        parser.error("no workloads")
    rows = list(summary(prs, fields, args.budget))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
