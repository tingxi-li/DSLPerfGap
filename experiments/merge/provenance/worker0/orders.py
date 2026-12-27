"""Independently rerun proposed policies in their actual input order."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import time

import numpy as np

from .analyze import schema, DEFAULT, DEV, THRESH
from .build import RESULTS
from .cohort import completed, read
from .policies import first_alarms, POLICIES, BUDGETS, METRICS
from .stats import data, write_csv

EXTRA_FILES = ("orders.py", "ORDER.md", "analyze.py", "policies.py", "stats.py")
ARMS = ("cohort", "dispatch", "history", "lineage")
SERIES = ("new", "dispatch", "history", "lineage")
BASE = RESULTS/"orders"


@lru_cache(maxsize=4)
def grid(arm):
    return schema(arm)[1]


def prefix(arm, i, policy, trial):
    rows = list(grid(arm)[i].values())
    dev, *queries = sorted(rows, key=lambda x: int(x["minimum"]))
    assert int(dev["minimum"]) == 0
    if policy == "uniform":
        random.Random(510423+31000*trial+i).shuffle(queries)
    else:
        assert policy in POLICIES
        queries.sort(key=lambda x: int(x[policy]))
    return [dev] + queries[:2]


def path(base, arm, i, policy, trial):
    return base/arm/f"{i}-{policy}-{trial}.jsonl.gz"


def worker(arm, i, policy, trial, out):
    from . import cohort, fg_bench, fi_bench, lineage_bench
    module = dict(cohort=cohort, history=fg_bench, dispatch=fi_bench, lineage=lineage_bench)[arm]
    args = dict(files=module.FILES+EXTRA_FILES, batch="order-"+policy,
                extra_seed=40000 if arm == "cohort" else 2500)
    selected = prefix(arm, i, policy, trial)
    if arm == "cohort":
        module.worker(i, trial, selected, out, **args)
    else:
        module.worker(i, trial, out, schedule=selected, **args)


def eligible(tables, arms=ARMS, only=None):
    return {(r["study"], int(r["id"])): r for r in read(tables/"prs.csv")
            if r["study"] in arms and r["series"] in SERIES and r.get("primary") == "1"
            and (not only or int(r["id"]) in only)}


def run(args):
    prs = eligible(args.tables, args.arm, args.only)
    assert prs
    errors = []
    for trial in args.run:
        jobs = [(arm, i, policy) for arm, i in sorted(prs) for policy in POLICIES]
        random.Random(97075+trial).shuffle(jobs)
        for arm, i, policy in jobs:
            target = path(args.out, arm, i, policy, trial)
            if completed(target):
                continue
            cmd = [sys.executable, "-u", "-m", "experiments.merge.orders",
                   "--worker", arm, str(i), policy, str(trial), "--out", str(target)]
            start = time.perf_counter()
            ret = subprocess.run(cmd)
            print("status", arm, i, policy, trial, ret.returncode,
                  round(time.perf_counter()-start, 2), flush=True)
            if ret.returncode:
                errors.append((trial, arm, i, policy))
    if errors:
        raise RuntimeError(errors)


def scan(folder, tables, arms=ARMS, only=None):
    prs = eligible(tables, arms, only)
    pairs = {(r["study"], int(r["id"]), int(r["index"])): r
             for r in read(tables/"pairs.csv") if r["valid"] == "1"}
    for (arm, i), p in sorted(prs.items()):
        for policy in POLICIES:
            for r in range(3):
                log = data(path(folder, arm, i, policy, r))
                task = log[1]
                seq = [int(d["index"]) for d in prefix(arm, i, policy, r)]
                assert task["schedule"] == seq
                assert task["batch"] == "order-"+policy and task["id"] == i and task["run"] == r
                times = {x["index"]: x for x in log if x["kind"] in ("time", "failed")}
                cost = {x["index"]: x["elapsed_s"] for x in log if x["kind"] == "cost"}
                assert list(times) == list(cost) == seq
                for j, idx in enumerate(seq):
                    t = times[idx]
                    c = pairs[arm, i, idx]
                    valid = t.get("valid", False)
                    ratio = None
                    if valid:
                        assert len(t["checks"]) == 10 and len(t["order"]) == 31
                        ratio = st.median(b/a for a, b in zip(t["samples"]["old"],
                                                              t["samples"]["new"], strict=True))
                    yield dict(study=arm, id=i, pr=int(p["pr"]), truth=int(p["harm"]), policy=policy,
                               repeat=r, position=j, index=idx, name=c["name"], valid=int(valid),
                               label=int(c["harmed"]), ratio=ratio, seconds=cost[idx],
                               ratio0=float(c["ratio0"]), seconds0=float(c["seconds0"]))


def score(raw):
    groups = defaultdict(list)
    for row in raw:
        groups[row["study"], row["id"], row["policy"], row["repeat"]].append(row)
    for (arm, i, policy, trial), items in groups.items():
        dev, *qs = sorted(items, key=lambda x: x["position"])
        if not all(c["valid"] for c in items):
            continue
        order = np.array([list(range(len(qs)))])
        label = [x["label"] for x in qs]
        for method, rat, cost in [("replay", "ratio0", "seconds0"),
                                  ("new_cost", "ratio0", "seconds"), ("observed", "ratio", "seconds")]:
            alarms = [x[rat] > THRESH for x in qs]
            seconds = [x[cost] for x in qs]
            for unit, levels in [("queries", (1, 2)), ("seconds", BUDGETS)]:
                for k in levels:
                    z = first_alarms(order, alarms, label, seconds, unit, k, truth=dev["truth"])
                    yield dict(study=arm, id=i, policy=policy, repeat=trial, method=method,
                               unit=unit, budget=k, truth=dev["truth"],
                               admitted=int(dev["ratio"] <= 1/DEV), **z)


def aggregate(scores):
    by_round = defaultdict(list)
    for row in scores:
        by_round[tuple(row[k] for k in ("study", "policy", "method", "unit", "budget", "repeat"))].append(row)
    keys = sorted(set(k[:-1] for k in by_round))
    for key in keys:
        arm, policy, method, unit, k = key
        blocks = [by_round[key+(r,)] for r in range(3)]
        ids = set.intersection(*({c["id"] for c in block} for block in blocks))
        rows = [c for block in blocks for c in block if c["id"] in ids]
        n = len(ids)
        assert len(rows) == n*3 and n > 0
        harm = sum(r["truth"] for r in rows)//3
        values = {k: sum(c[k] for c in rows)/3 for k in (*METRICS, "admitted")}
        hit = [sum(c["hit"] for c in b if c["id"] in ids) for b in blocks]
        yield dict(study=arm, policy=policy, method=method, unit=unit, budget=k, n=n, harmful=harm,
                   min_hit=min(hit), max_hit=max(hit), median_s=st.median(c["seconds"] for c in rows),
                   mean_s=values["seconds"]/n, **values)


def report(args):
    raw = list(scan(args.out, args.tables, args.arm, args.only))
    assert raw
    scores = list(score(raw))
    for filename, rows in [("cases", raw), ("runs", scores), ("summary", list(aggregate(scores)))]:
        write_csv(args.tables/("order_"+filename+".csv"), rows)
    print(len(raw), "measurements,", sum(not x["valid"] for x in raw), "invalid")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tables", type=Path, default=DEFAULT)
    p.add_argument("--arm", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--run", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--worker", nargs=4)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.worker:
        name, case, method, rep = a.worker
        worker(name, int(case), method, int(rep), a.out)
    elif a.report:
        report(a)
    else:
        run(a)
