"""First-alarm comparisons with and without elapsed-cost censoring."""
from collections import defaultdict
from itertools import combinations, permutations
from math import comb

import numpy as np

from .analyze import DEFAULT, analyze, subsets
from .stats import write_csv

FIXED = ("minimum", "maximum", "extremes", "boundary", "path")
POLICIES = FIXED + ("uniform",)
COUNTS = (1, 2, 3, 5)
BUDGETS = (.25, 1., 5.)
METRICS = ("hit", "located", "miss", "false", "unconfirmed", "alarm", "late",
           "late_hit", "over", "over_s", "seconds", "cases", "completed")


def first_alarms(order, is_alarm, is_label, seconds, unit, value, truth=None):
    """Evaluate a matrix of permutations, stopping on the first positive screen.

    A case can start if the previous one finished before the budget. An alarm
    at the deadline counts. A late case still incurs its full cost. A 'hit'
    can include a warning on another input of a harmful PR. 'located' requires
    that the warned input itself has a positive independent confirmation.
    """
    if truth is None:
        truth = bool(np.any(is_label))
    alarm, label, cost = [np.asarray(x)[order] for x in (is_alarm, is_label, seconds)]
    assert np.all(cost > 0)
    alarm, label = alarm.astype(bool), label.astype(bool)
    early = np.cumsum(alarm, axis=1) - alarm == 0
    total = cost.cumsum(1)
    if unit == "queries":
        started = early & (np.arange(order.shape[1])[None, :] < value)
        on_time = started
    elif unit == "seconds":
        previous = np.pad(total[:, :-1], ((0, 0), (1, 0)), constant_values=0)
        started = early & (previous < value)
        on_time = started & (total <= value)
    else:
        raise ValueError(unit)
    flagged = (on_time & alarm).any(1)
    correct = (on_time & alarm & label).any(1)
    late = (started & ~on_time & alarm).any(1)
    reported = flagged.mean()
    charged = np.where(started, cost, 0.).sum(1)
    return dict(hit=reported * truth, located=correct.mean(), miss=(1-reported)*truth,
                false=reported * (not truth), unconfirmed=reported-correct.mean(),
                alarm=reported, late=late.mean(), late_hit=late.mean()*truth,
                over=(started & ~on_time).any(1).mean(),
                over_s=np.maximum(charged-value, 0).mean() if unit == "seconds" else 0.,
                seconds=charged.mean(), cases=started.sum(1).mean(), completed=on_time.sum(1).mean())


def uniform_count(is_alarm, is_label, seconds, limit):
    """Exact hypergeometric detection and expected charged cost, no replacement."""
    n, m = len(is_alarm), int(np.sum(is_alarm))
    truth = bool(np.any(is_label))
    k = min(limit, n)
    # Each non-alarm is exchangeable among non-alarms, each alarm likewise.
    p = 1 - comb(n-m, k)/comb(n, k)
    length = sum(comb(n-m, i)/comb(n, i) for i in range(k))
    alarm = np.asarray(is_alarm, dtype=bool)
    label = np.asarray(is_label, dtype=bool)
    location = p * np.sum(alarm & label) / m if m else 0.
    cost = p * (np.mean(np.asarray(seconds)[alarm]) if m else 0)
    cost += (length-p) * (np.mean(np.asarray(seconds)[~alarm]) if m < n else 0)
    return dict(hit=p*truth, located=location, miss=(1-p)*truth, false=p*(not truth),
                unconfirmed=p-location, alarm=p, late=0., late_hit=0., over=0., over_s=0.,
                seconds=cost, cases=length, completed=length)


def uniform_orders(n, seed, mc=20_000):
    if n <= 7:
        return np.array(list(permutations(range(n))))
    return np.random.default_rng(seed).random((mc, n)).argsort(axis=1)


def strategy_rows(p, queries, seed=27019):
    assert p["primary"] and all(not c["dev"] for c in queries)
    assert len(queries) == p["n_held"]
    queries = sorted(queries, key=lambda c: c["index"])
    alarm = [c["alarm"] for c in queries]
    label = [c["harmed"] for c in queries]
    seconds = [c["seconds0"] for c in queries]
    assert int(any(label)) == p["harm"]
    for method in POLICIES:
        if method == "uniform":
            order = uniform_orders(len(queries), seed+p["id"])
        else:
            priority = [c[method] for c in queries]
            assert sorted(priority) == list(range(1, len(queries)+1))
            order = np.array([np.argsort(priority)])
        for unit, levels in [("queries", COUNTS), ("seconds", BUDGETS)]:
            for k in levels:
                if unit == "queries" and method == "uniform":
                    scores = uniform_count(alarm, label, seconds, k)
                else:
                    scores = first_alarms(order, alarm, label, seconds, unit, k)
                yield dict(study=p["study"], id=p["id"], project=p["project"], pr=p["pr"],
                           harm=p["harm"], policy=method, unit=unit, budget=k, **scores)


def summarize(group, rows, name, additional=None):
    admitted = [p for p in group if p.get("primary")]
    sample = {(p["study"], p["id"]) for p in admitted}
    harm = sum(p["harm"] for p in admitted)
    groups = defaultdict(list)
    for row in rows:
        if (row["study"], row["id"]) in sample:
            groups[row["unit"], row["budget"], row["policy"]].append(row)
    for (unit, value, policy), items in groups.items():
        assert len(items) == len(admitted)
        totals = {k: sum(i[k] for i in items) for k in METRICS}
        row = dict(subset=name, policy=policy, unit=unit, budget=value, n=len(admitted),
                   harmful=harm, **totals)
        row.update(recall=totals["hit"]/harm if harm else None,
                   miss_rate=totals["miss"]/harm if harm else None,
                   localized_recall=totals["located"]/harm if harm else None,
                   mean_s=totals["seconds"]/len(admitted),
                   fpr=totals["false"]/(len(admitted)-harm) if len(admitted) > harm else None)
        if additional:
            row.update(additional(items))
        yield row


def evaluate(prs, pairs, dest=DEFAULT):
    by_pr = defaultdict(list)
    for c in pairs:
        if not c["dev"]:
            by_pr[c["study"], c["id"]].append(c)
    rows = []
    for p in prs:
        if p.get("primary"):
            rows.extend(strategy_rows(p, by_pr[p["study"], p["id"]]))
    table = []
    for name, group in subsets(prs):
        table.extend(summarize(group, rows, name))
    write_csv(dest/"policies.csv", table)
    write_csv(dest/"policy_prs.csv", rows)
    return rows, table


if __name__ == "__main__":
    tables = analyze()
    evaluate(tables["prs"], tables["pairs"])
