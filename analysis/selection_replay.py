"""Replay backend selection across two shapes on the same GPU, using saved CSVs.

Run with python3 analysis/selection_replay.py. This compares timing labels only.
No claim of numerical equivalence, fixed tuning, or actual deployment is implied.
"""

import csv
import math
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "ViperBench" / "results"
PROFILES = {"A100": "profile.A100-SXM4-40GB.csv", "GH200": "profile.GH200-480GB.csv"}
BACKENDS = ("pytorch", "triton", "tilelang")  # Prefer the incumbent on exact ties.
SHAPES = ("small", "large")


def complete_cases(path):
    cases = {}
    inputs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            op, size, impl = row["kernel"], row["size"], row["impl"]
            if op == "attention" or size not in SHAPES or impl not in BACKENDS:
                continue
            if inputs.setdefault((op, size), row["input_desc"]) != row["input_desc"]:
                raise ValueError(f"Mismatched inputs for {op} {size}")
            times = cases.setdefault(op, {s: {} for s in SHAPES})[size]
            if impl in times:
                raise ValueError(f"Duplicate timing for {op} {size} {impl}")
            value = row["latency_ms"]
            times[impl] = float(value) if value != "ERROR" else math.nan
    for op, sizes in sorted(cases.items()):
        if all(0 < times.get(b, math.nan) < math.inf for times in sizes.values() for b in BACKENDS):
            yield op, sizes
        else:
            print("Excluded incomplete case:", op)


def replay(cases, source, target):
    changed, costly, replacements = [], [], []
    print(f"\n{source} -> {target}")
    for op, sizes in cases.items():
        src, dst = sizes[source], sizes[target]
        pick = min(BACKENDS, key=src.get)
        best = min(BACKENDS, key=dst.get)
        speedup = src["pytorch"] / src[pick]
        overhead = dst[pick] / dst["pytorch"]
        regret = dst[pick] / dst[best] - 1
        if pick != best:
            changed.append(op)
            print(f"  {op}: {pick} -> {best}, source speedup {speedup:.3f}x,"
                  f" target time / PyTorch {overhead:.3f}x, regret {regret:.1%}")
        if dst[pick] >= 1.20 * dst[best]:
            costly.append(op)
        if pick != "pytorch":
            replacements.append((op, speedup, overhead))
    print(f"Winner changed {len(changed)}/{len(cases)}, "
          f"target time >=1.20x best {len(costly)}/{len(cases)}")
    for margin in (1.00, 1.10, 1.25):
        eligible = [(op, ratio) for op, gain, ratio in replacements if gain >= margin]
        harmful = [op for op, ratio in eligible if ratio >= 1.20]
        print(f"Among replacements at >={margin:.2f}x speedup, target time >=1.20x PyTorch "
              f"{len(harmful)}/{len(eligible)}", ", ".join(harmful))


if __name__ == "__main__":
    for gpu, filename in PROFILES.items():
        print(f"\n{gpu} ({filename}), excluding attention")
        data = dict(complete_cases(RESULTS / filename))
        replay(data, "large", "small")
        replay(data, "small", "large")
