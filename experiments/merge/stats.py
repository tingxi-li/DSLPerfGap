"""Common paired analyses. All timings are in microseconds unless labeled."""
from functools import lru_cache
from itertools import chain
import gzip
import json
import math
from pathlib import Path

import numpy as np


def data(path, complete=True):
    with gzip.open(path, "rt") as f:
        records = [json.loads(line) for line in f]
    if complete:
        assert records[0]["kind"] == "env" and records[-1]["kind"] == "done", path
    return records


def flatten_hw(records):
    for r in records:
        if "hw" in r:
            yield r["hw"]
        yield from r.get("snapshots", {}).values()


@lru_cache(maxsize=64)
def median_indices(n, draws=10_000, seed=559681):
    """10,000 draws of the sample median's rank, reused across equal-sized cells.

    For odd n, sorting values and sampling ranks instead of raw pairs gives
    exactly the same bootstrap law. Reusing ranks stabilizes numerical noise
    across cells. These are marginal intervals, never a joint/bootstrap sample
    of independent processes or of a population of PRs.
    """
    assert n > 0 and n % 2
    arr = np.random.default_rng(seed).integers(n, size=(draws, n), dtype=np.int32)
    return np.partition(arr, n//2, axis=1)[:, n//2].copy()


def interval(samples, seed=559681):
    a = np.sort(np.asarray(samples, dtype=float))
    if len(a) % 2:
        idx = median_indices(len(a), seed=seed)
        estimates = a[idx]
    else:
        idx = np.random.default_rng(seed).integers(len(a), size=(10_000, len(a)))
        estimates = np.median(a[idx], axis=1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return tuple(map(float, (np.median(a), lo, hi)))


def lower_rank(n, count=1, alpha=.05):
    """1-based exact one-sided order bound with Bonferroni factor count.

    Valid for independent observations conditional on the process. Returns
    zero when n cannot resolve the requested tail probability.
    """
    mass = 0
    for k in range(n):
        mass += math.comb(n, k)
        if mass * count > alpha * 2**n:
            return k
    return n


def bound(a, count=1):
    k = lower_rank(len(a), count)
    return float(np.sort(a)[k-1]) if k else None


def pair(x, y):
    a, b = [np.asarray(v, dtype=float) for v in (x, y)]
    assert a.ndim == 1 and a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all() and (b > 0).all()
    ratio = b/a
    delta = b-a
    med, lo, hi = interval(ratio)
    gap, lower, upper = interval(delta)
    return dict(old_us=float(np.median(a)), new_us=float(np.median(b)),
                ratio=med, lo=lo, hi=hi, delta=gap, delta_lo=lower, delta_hi=upper)


def two_arm(row, pr_count, family_count):
    samples = row["samples"]
    a, b = np.array(samples["old"]), np.array(samples["new"])
    assert len(a) == len(b) == len(row["order"]) == 31
    assert all(sorted(p) == ["new", "old"] for p in row["order"])
    first = np.array([p[0] == "old" for p in row["order"]])
    rat = b/a
    return dict(**pair(a, b), pr_lo=bound(rat, pr_count), family_lo=bound(rat, family_count),
                n_old_first=int(first.sum()), old_first=float(np.median(rat[first])),
                new_first=float(np.median(rat[~first])),
                above20=int(np.sum(rat > 1.2)), below10=int(np.sum(rat <= 1/1.1)))


def write_csv(path, rows):
    """Union the fields of successful and failed trials."""
    import csv
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    columns = list(dict.fromkeys(chain.from_iterable(rows)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
