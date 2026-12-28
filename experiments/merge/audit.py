"""Verify provenance and structure, then emit a per-process clock and seed inventory.

This is offline. It reads every completed raw measurement, including held-out
and actual-order tests. Analysis-specific checks are in the report modules.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics as st

from .build import HERE, RESULTS
from .stats import data, flatten_hw, write_csv


@lru_cache(maxsize=None)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def source(name, digest):
    # Two pairs of historical files are byte-identical. The published
    # protocol ledger names residency1 in both cases. Directory enumeration
    # order differs across filesystems, including the Ada host's XFS volume.
    archived = sorted((HERE/"provenance").glob("*/"+name),
                      key=lambda p: (p.parent.name != "residency1", p))
    paths = [HERE / name, HERE.parent / "pilot" / name, *archived]
    return next((p for p in paths if p.is_file() and sha(p) == digest), None)


def protocols():
    for m in sorted(HERE.glob("*protocol.sha256")):
        for line in m.read_text().splitlines():
            key, name = line.split(maxsplit=1)
            path = source(name, key)
            assert path, (name, key)
            yield dict(protocol=m.name, file=name, digest=key,
                       source=path.relative_to(HERE.parent), current=int(path == HERE/name))


def analyze(path, root):
    rows = data(path)
    env = rows[0]
    digests = env["digest"]
    mismatches = []
    for k, h in digests.items():
        p = source(k, h)
        assert p, (path, k, h)
        if HERE/"provenance" in p.parents:
            mismatches.append(str(p.relative_to(HERE)))
    assert not any(row.get("smoke", False) for row in rows), path
    assert sum(row["kind"] == "done" for row in rows) == 1
    assert all(a["s"] <= b["s"] for a, b in zip(rows, rows[1:])), path
    samples = list(flatten_hw(rows))
    assert samples
    # Consecutive replays and upstream time estimators have distinct schemas.
    # Timing metrics and all task-specific fields are checked separately.
    n = Counter(r["kind"] for r in rows)
    invalid = sum(not r["valid"] for r in rows if "valid" in r)
    return dict(arm=str(path.parent.relative_to(root)), job=path.name.removesuffix(".jsonl.gz"),
                file_sha=sha(path), seed=env["seed"], duration_s=rows[-1]["s"],
                peak_bytes=max(r.get("allocated", 0) for r in rows), n_times=n["time"], n_checks=n["check"],
                n_failed=n["failed"], n_invalid=invalid, n_hw=len(samples),
                others=max(r["other"] for r in samples), sm_min=min(r["sm"] for r in samples),
                sm_max=max(r["sm"] for r in samples), mem_min=min(r["mem"] for r in samples),
                mem_max=max(r["mem"] for r in samples), watts_max=max(r["watts"] for r in samples),
                temp_max=max(r["temp"] for r in samples), archived="|".join(mismatches),
                code_sha=hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
                **{k: env[k] for k in ("gpu", "driver", "cuda", "nvcc", "python", "git")},
                **env["packages"])


def summary(arm, members):
    return dict(arm=arm, files=len(members),
                logged_hours=sum(x["duration_s"] for x in members)/3600,
                peak_gib=max(x["peak_bytes"] for x in members)/2**30,
                **{k: sum(x[k] for x in members) for k in ("n_times", "n_checks", "n_failed",
                                                          "n_invalid", "n_hw")},
                **{k: max(x[k] for x in members) for k in ("others", "watts_max", "temp_max",
                                                           "sm_max", "mem_max")},
                **{k: min(x[k] for x in members) for k in ("sm_min", "mem_min")},
                median_s=st.median(x["duration_s"] for x in members),
                archived=sum(bool(x["archived"]) for x in members))


def main(args):
    frozen = list(protocols())
    groups = defaultdict(list)
    inventory = []
    for f in sorted(args.root.rglob("*.jsonl.gz")):
        if args.arm and str(f.parent.relative_to(args.root)) not in args.arm:
            continue
        row = analyze(f, args.root)
        inventory.append(row)
        groups[row["arm"]].append(row)
    assert inventory
    for k in ("gpu", "driver", "cuda", "nvcc", "python", "torch", "triton"):
        assert len({x[k] for x in inventory}) == 1, k
    collection = [summary(arm, mem) for arm, mem in groups.items()]
    collection.append(summary("all", inventory))
    write_csv(args.dest/"protocol_files.csv", frozen)
    write_csv(args.dest/"inventory.csv", inventory)
    write_csv(args.dest/"hardware.csv", collection)
    print(collection[-1])
    total = collection[-1]
    assert total["others"] == 0
    if args.sm:
        assert total["sm_min"] == total["sm_max"] == args.sm
    if args.mem:
        assert total["mem_min"] == total["mem_max"] == args.mem


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=RESULTS)
    p.add_argument("--dest", type=Path, default=RESULTS/"tables")
    p.add_argument("--arm", nargs="+")
    p.add_argument("--sm", type=int)
    p.add_argument("--mem", type=int)
    main(p.parse_args())
