"""Separate, descriptive replay of IBM's released H100 workload medians (CC BY 4.0)."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from .assets import ENTRIES, ensure_swe
from .report import HERE, RESULTS, save


def replay():
    ensure_swe()
    rows, prs = [], defaultdict(dict)
    with (HERE / "matrix.csv").open() as f:
        for r in csv.DictReader(f):
            path = ENTRIES / r["entry"] / "results/target.json"
            source = json.loads(path.read_text())["runs"][-1]
            assert source["metadata"]["gpu"] == "NVIDIA H100 80GB HBM3"
            item = next(w for w in source["workloads"] if w["workload"] == r["name"])
            baseline = next(iter(item["source_baseline_ms"]), None)
            before = item["source_baseline_ms"].get(baseline)
            rel = item["target_ms"]/before if item["passed"] and before and item["target_ms"] else None
            row = dict(entry=r["entry"], index=r["index"], name=r["name"], baseline=baseline,
                       source_ms=before, target_ms=item["target_ms"], passed=item["passed"], relative=rel)
            rows.append(row)
            prs[r["entry"]][int(r["size_rank"])] = rel
    return rows, prs


if __name__ == "__main__":
    import sys
    data, pr = replay()
    save(Path(sys.argv[1] if len(sys.argv) > 1 else RESULTS) / "published_h100.csv", data)
    eligible = {e: v for e, v in pr.items() if len(v) == 6 and all(v.values()) and v[0] <= 1/1.1}
    print(len(data), len(pr), len(eligible))
    for key, v in eligible.items():
        if max(v.values()) > 1.20:
            print(key, round(1/v[0], 3), round(max(v.values()), 3))
