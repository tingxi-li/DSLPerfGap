"""Reconcile dispatch attempts with successful NVML monitor intervals.

One job may write many raw files, for example the CoaT suite. The enclosing
dispatch interval includes Python startup and any scheduler pauses. Use only
the inner samples for estimates. RQ2 and capacity probes use separate drivers.
"""
from collections import Counter
import json
from pathlib import Path

from .primary import read, write


def target(path):
    assert not Path(path).is_absolute() and ".." not in Path(path).parts
    if path.startswith("replicas/gpu"):
        return path
    name = path.removeprefix("source/experiments/merge/")
    if name.startswith("results/"):
        return "merge/" + name.removeprefix("results/")
    assert name.startswith("attempts/"), path
    return name


def verify(root, out):
    """Require a unique successful launcher for every active guarded dispatch."""
    records = {r["path"]: r for r in read(out / "records.csv")
               if r["path"].startswith(("merge/", "attempts/", "replicas/"))}
    traces = {r["monitor"]: r for r in read(out / "traces.csv")}
    expected = {r["monitor"] for r in records.values()}
    seen = set()
    rows = []
    for gpu in range(4):
        count = Counter()
        last = {}
        with (root / "dispatch" / f"gpu{gpu}.jsonl").open() as f:
            for line in f:
                a = json.loads(line)
                name = target(a["path"])
                result = a["result"]
                assert a["gpu"] == gpu and 0 < a["start"] < a["end"]
                assert result in ("done", "retained", "error", "no_valid_probe")
                assert bool(a.get("error")) == (result == "error")
                assert a["command"][1:3] == ["-u", "-m"]
                count[result] += 1
                count["retries"] += a.get("retries", 0)
                last[name] = result
                if result != "done":
                    continue
                item = records[name]
                tag = item["monitor"]
                trace = traces[tag]
                assert int(item["gpu"]) == gpu == int(trace["gpu"])
                if not (a["start"] <= int(trace["start_ns"]) < int(trace["end_ns"]) <= a["end"]):
                    # The earlier completed run was superseded. Only the new
                    # interval can appear in records.csv and in an estimate.
                    count["superseded"] += 1
                    continue
                assert tag not in seen, name
                seen.add(tag)
                count["active"] += 1
                count["files"] += int(trace["files"])
        for name, status in last.items():
            assert status != "error", name
            assert (status == "no_valid_probe") == (name not in records), name
        rows.append(dict(gpu=gpu, **{k: count[k] for k in
                         ("done", "active", "files", "superseded", "retained", "no_valid_probe", "error", "retries")}))
    assert seen == expected, sorted(expected ^ seen)[:5]
    assert sum(r["files"] for r in rows) == len(records)
    write(out / "dispatch_summary.csv", rows)
    print("Matched", len(seen), "NVML intervals to dispatch records for", len(records), "files")

