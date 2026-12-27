"""Offline audit of initial checks on Git interventions.

An independent reference can flag an input even when old and new agree
exactly. Keep these exclusions separate from subsequent performance labels.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import DEFAULT
from .build import HERE, RESULTS
from .design import read
from .stats import data, write_csv

PROBES = {"history": "preflight", "dispatch": "check_dispatch",
          "lineage": "check_lineage", "native": "check_native", "replication": "check_replication"}


def diagnostic(record, loaded):
    """Extract all oracle checks. Keep the last line of exceptions for review."""
    errors = {**record.get("errors", {}), **loaded}
    if record.get("error"):
        errors["worker"] = record["error"]
    details = record.get("checks", [])
    assert len(details) <= 1
    tests = details[0]["checks"] if details else {}
    flags = {k: None if k not in tests else int(tests[k]["passed"]) for k in ("old", "new", "pair")}
    valid = int(record.get("valid", False))
    assert valid == (not errors and all(flags.values()))
    msg = " | ".join(k+" "+str(v).strip().splitlines()[-1][:280] for k, v in sorted(errors.items()))
    if loaded:
        why = "load"
    elif errors:
        why = "execution"
    elif not valid:
        why = "numeric"
    else:
        why = "ok"
    exact = tests["pair"].get("exact") if "pair" in tests else None
    return dict(valid=valid, status=why, **flags, pair_exact=None if exact is None else int(exact),
                detail=msg, pair_only_miss=int(flags["pair"] == 1 and not valid),
                exact_pair_miss=int(bool(exact) and not valid))


def collect(arm, root):
    design = defaultdict(dict)
    for row in read(HERE/(arm+"_inputs.csv")):
        design[int(row["id"])][int(row["index"])] = row
    ids = {int(r["pr"]): r for r in read(HERE/(arm+".csv"))}
    folder = root/PROBES[arm]
    if arm == "history" and not (folder / "1174-0.jsonl.gz").exists():
        design.pop(1174)  # Only the original frozen preflight contains that PR.
    assert {p.name for p in folder.glob("*.jsonl.gz")} == {f"{i}-0.jsonl.gz" for i in design}
    for i, inputs in design.items():
        records = data(folder/f"{i}-0.jsonl.gz")
        assert sum(x["kind"] == "time" for x in records) == 0
        task = next(x for x in records if x["kind"] == "task")
        assert task["id"] == i and task["run"] == 0
        loaded = next(x for x in records if x["kind"] == "loaded").get("errors", {})
        checks = [x for x in records if x["kind"] in ("probe", "failed")]
        assert [x["index"] for x in checks] == task["schedule"]
        assert sorted(task["schedule"]) == sorted(inputs)
        for record in checks:
            k = record["index"]
            row = inputs[k]
            assert row["name"] == record["workload"]
            gate = int(row["documented"]) if arm == "native" else int(k == 0)
            yield dict(study=arm, pr=i, url=ids[i]["url"], family=row["family"], index=k,
                       name=row["name"], dev=gate, **diagnostic(record, loaded))


def report(arms=PROBES, root=RESULTS, dest=DEFAULT):
    outcomes = []
    counts = []
    for arm in arms:
        sample = list(collect(arm, root))
        outcomes.extend(sample)
        totals = Counter(x["status"] for x in sample)
        per_pr = defaultdict(list)
        for x in sample:
            per_pr[x["pr"]].append(x)
        counts.append(dict(study=arm, changes=len(per_pr), tried=len(sample), ok=totals["ok"],
                           load=totals["load"], execution=totals["execution"], numeric=totals["numeric"],
                           pair_only_miss=sum(x["pair_only_miss"] for x in sample),
                           exact_pair_miss=sum(x["exact_pair_miss"] for x in sample),
                           any_valid=sum(any(x["valid"] for x in a) for a in per_pr.values()),
                           all_valid=sum(all(x["valid"] for x in a) for a in per_pr.values()),
                           all_dev_valid=sum(all(x["valid"] for x in a if x["dev"])
                                             for a in per_pr.values())))
    write_csv(dest/"preflight.csv", outcomes)
    write_csv(dest/"preflight_counts.csv", counts)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", nargs="+", default=list(PROBES), choices=PROBES)
    p.add_argument("--dest", type=Path, default=DEFAULT)
    p.add_argument("--root", type=Path, default=RESULTS)
    args = p.parse_args()
    for result in report(args.study, args.root, args.dest):
        print(result)
