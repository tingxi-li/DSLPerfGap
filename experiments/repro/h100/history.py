"""Check the link from each preflight decision to the three timed runs."""
from collections import defaultdict
import gzip
import json

from comparison import ROOT, describe, probes

CHECKED = {"history", "lineage", "replication"}
ARMS = CHECKED | {"dispatch", "native"}
BOARDS = {"a100": "NVIDIA A100-SXM4-40GB", "h100": "NVIDIA H100 PCIe"}


def collect(root, design, device, arms=ARMS):
    expected = defaultdict(dict)
    for row in design:
        group = row["study"]
        if group in arms and (group not in CHECKED or int(row[device + "_valid"])):
            expected[group, int(row["pr"])][int(row["index"])] = row["name"]
    scheduled = {(g, f"{p}-{run}.jsonl.gz") for g, p in expected for run in range(3)}
    present = {(g, f.name) for g in arms for f in (root / g).glob("*.jsonl.gz")}
    if device == "a100":
        present.discard(("history", "1174-0.jsonl.gz"))
    assert present == scheduled, sorted(present ^ scheduled)[:10]
    data = defaultdict(list)
    for (group, pr), inputs in expected.items():
        for run in range(3):
            with gzip.open(root / group / f"{pr}-{run}.jsonl.gz", "rt") as stream:
                records = list(map(json.loads, stream))
            assert records[0]["gpu"] == BOARDS[device] and records[-1]["kind"] == "done"
            task, = [x for x in records if x["kind"] == "task"]
            assert (task["batch"], task["id"], task["run"]) == (group, pr, run)
            rows = [x for x in records if x["kind"] in ("time", "failed")]
            assert task["schedule"] == [r["index"] for r in rows]
            assert sorted(task["schedule"]) == sorted(inputs)
            for position, r in enumerate(rows):
                i = r["index"]
                assert r["workload"] == inputs[i]
                if r["kind"] == "time":
                    assert len(r["checks"]) == 10
                entry = describe({"baseline_checks": [], **r})
                checks = r.get("checks", [])
                entry.update(kind=r["kind"], run=run, position=position, seed=r.get("seed", ""),
                             order="".join(seq[0][0] for seq in r.get("order", [])))
                for side in ("old", "new", "pair"):
                    values = [c["checks"][side] for c in checks if side in c["checks"]]
                    entry[side + "_tested"] = len(values)
                    entry[side + "_misses"] = sum(not v["passed"] for v in values)
                data[group, pr, i].append(entry)
    return data


def compare(directory, results, arms=ARMS):
    design = [x for x in probes(directory) if x["study"] in arms]
    a = collect(ROOT / "merge/results", design, "a100", arms)
    h = collect(results, design, "h100", arms)
    inputs, records = [], []
    for x in design:
        key = (x["study"], int(x["pr"]), int(x["index"]))
        tag = {k: x[k] for k in ("study", "url", "pr", "index", "name", "dev")}
        summary = dict(tag)
        for device, values in (("a100", a[key]), ("h100", h[key])):
            summary[device + "_preflight"] = x[device + "_status"]
            summary[device + "_runs"] = len(values)
            valid = sum(v["valid"] for v in values)
            summary[device + "_valid_runs"] = valid
            summary[device + "_all_valid"] = int(valid == 3)
            records.extend(dict(tag, device=device, **v) for v in values)
        summary["same_schedule"] = ""
        if a[key] and h[key]:
            fields = ("run", "position", "seed", "order")
            summary["same_schedule"] = int(all(old[f] == new[f] for old, new in
                                                zip(a[key], h[key], strict=True) for f in fields))
        inputs.append(summary)
    return inputs, records
