"""Keep deployed GroupNorm sites identical while using board-local timing increments."""
from collections import defaultdict

KEYS = ("model", "size", "batch")
RANKED = ("best", "worst", "accepted")
VALUES = ("delta0", "ratio0", "valid", *RANKED)


def match(fixed, observed):
    groups = defaultdict(list)
    rows = []
    for r in observed:
        key = tuple(r[k] for k in KEYS)
        idx = r["site"]
        expected = fixed[key][idx]
        assert len(groups[key]) == idx
        assert expected.keys() == r.keys()
        assert all(expected[k] == r[k] for k in r.keys() - set(VALUES)), (key, idx)
        row = {k: r[k] for k in (*KEYS, "site", "name", "signature", "width", "node")}
        for name in VALUES:
            row["a100_" + name] = expected[name]
            row["ada_" + name] = r[name]
        rows.append(row)
        groups[key].append(r)
    assert fixed.keys() == groups.keys() and all(len(fixed[k]) == len(groups[k]) for k in fixed)
    return dict(groups), rows


def local():
    from experiments.merge.rollout_design import settings, sites
    grouped, rows = match(sites(), settings())
    assert (len(grouped), len(rows)) == (8, 412)
    return grouped, rows

