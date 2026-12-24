"""Derive an execution order without using individual test latencies."""
import csv
import random
from collections import defaultdict
from itertools import permutations

from .report import HERE, RESULTS

POLICIES = ("minimum", "next_largest", "few_rows", "random1", "random2", "random3")
CACHES = ("fresh", "reuse")


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def plan(root=RESULTS):
    matrix = defaultdict(list)
    for row in read_rows(HERE / "matrix.csv"):
        matrix[row["entry"]].append(row)
    rng = random.Random(12829741)
    jobs = []
    for row in read_rows(root / "baseline_checks.csv"):
        if row["mode"] != "preferred" or row["admit"] != "True":
            continue
        entry = row["entry"]
        dev, *rest = matrix[entry]
        assert dev["name"] == row["development"] and len(rest) == 5
        smallest = sorted(rest, key=lambda r: int(r["size_rank"]))
        few_rows = sorted(rest, key=lambda r: int(r["rows_rank"]))
        orders = [smallest, smallest[::-1], few_rows, *rng.sample(list(permutations(rest)), 3)]
        for policy, order in zip(POLICIES, orders, strict=True):
            order_ids = [item["index"] for item in (dev, *order)]
            jobs.append(dict(entry=entry, policy=policy, baseline=row["dev_baseline"],
                             sequence=" ".join(order_ids)))
    rng.shuffle(jobs)
    return [dict(pair=i, **item) for i, item in enumerate(jobs)]


def filename(job, cache):
    pr = job["entry"].split("/")[1]
    return f'order-{pr}-{job["policy"]}-{cache}.jsonl.gz'


if __name__ == "__main__":
    tasks = plan()
    assert len(tasks) == 24*len(POLICIES)
    with (HERE / "schedule.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
