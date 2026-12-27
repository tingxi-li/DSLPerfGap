"""Standalone reconciliation of the RQ tables against the per-input exports.

The upstream raw log check is recheck.py. This independent pass uses only
the standard library and the published tables, not the analysis modules.
"""
import csv
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import isclose, prod
from pathlib import Path
from statistics import median
import json

BASE = Path(__file__).resolve().parent / "results/tables"


def load(table):
    with (BASE / (table + ".csv")).open() as f:
        return list(csv.DictReader(f))


def flat(record, key=""):
    if isinstance(record, dict):
        return {path: val for k, v in record.items()
                for path, val in flat(v, key + ("." if key else "") + k).items()}
    if isinstance(record, list):
        if not record:
            return {key: (list, ())}
        return {path: val for j, v in enumerate(record)
                for path, val in flat(v, f"{key}[{j}]").items()}
    return {key: (type(record), record)}


def change(x, y):
    a, b = flat(x), flat(y)
    if a.keys() != b.keys():
        return None
    return {k: (a[k], b[k]) for k in a if a[k] != b[k]}


def panels():
    source = {v["url"]: v for v in load("change_index")}
    assert len(source) == 174
    assert sum(int(v["eligible"]) for v in source.values()) == 164
    selected = {k for k, v in source.items() if v["admitted"] == "1"}
    base = {u: {} for u in selected}
    for x in load("workload_index"):
        if x["in_denominator"] == "1":
            assert x["dev"] == "0" and x["index"] not in base[x["url"]]
            base[x["url"]][x["index"]] = x
    points = {(x["url"], x["index"]): x for x in load("rq1_points")}
    profiles = {x["url"]: x for x in load("rq1_profiles")}
    inventory = {x["url"]: x for x in load("rq2_inventory")}
    assert set(base) == set(profiles) == set(inventory) == selected and len(base) == 125
    orders, slow, axis, other = {}, {}, {}, {}
    hist, labels = Counter(), Counter()
    for u, batch in base.items():
        c, p = source[u], profiles[u]
        ratio, delta, screen, tag = {}, {}, {}, {}
        for i, t in batch.items():
            q = points.pop((u, i))
            assert q["parameters"] == t["parameters"]
            loss = all(float(t["lo" + n]) > 1.2 for n in "12")
            gain = all(float(t["hi" + n]) <= 1 / 1.1 for n in "12")
            ruled = all(float(t["hi" + n]) <= 1.2 for n in "12")
            tag[i] = "loss" if loss else "gain" if gain else "not_loss" if ruled else "unresolved"
            assert q["label"] == tag[i] and loss == int(t["confirmed"])
            labels[tag[i]] += 1
            for name, book in (("delta", delta), ("ratio", ratio)):
                book[i] = (float(t[name + "1"]) + float(t[name + "2"])) * .5
                assert float(q[name]) == book[i]
            screen[i] = float(t["ratio0"])
        slow[u] = [k for k in tag if tag[k] == "loss"]
        other[u] = "unresolved" in tag.values()
        assert len(slow[u]) == int(p["losses"]) == int(c["losses"])
        assert int(p["gains"]) == list(tag.values()).count("gain")
        assert not slow[u] or "gain" in tag.values()
        assert max(ratio.values()) == float(p["confirmation_worst"])
        assert min(ratio.values()) == float(p["confirmation_best"])
        assert ratio[p["worst_id"]] == max(ratio.values())
        assert delta[p["worst_id"]] == float(p["worst_delta_us"])
        assert max(delta.values()) == float(p["max_delta_us"])
        assert isclose(float(p["confirmation_mean"]), prod(ratio.values()) ** (1/len(ratio)))
        orders[u] = (prod(screen.values()) ** (1/len(screen)), max(screen.values()))
        assert isclose(orders[u][0], float(p["screen_mean"])) and orders[u][1] == float(p["screen_worst"])
        late = c["frame"] in "IJKLM"
        hist[late, "admitted"] += 1
        hist[late, "n"] += len(batch)
        hist[late, "prs"] += int(bool(slow[u]))
        hist[late, "harm"] += len(slow[u])
        axes = reversals = 0
        for i, j in combinations(batch, 2):
            diff = change(json.loads(batch[i]["parameters"]), json.loads(batch[j]["parameters"]))
            if diff and len(diff) == 1:
                axes += 1
                reversals += {tag[i], tag[j]} == {"loss", "gain"}
        assert axes == int(inventory[u]["single"])
        assert reversals == int(inventory[u]["reversal"])
        axis[u] = axes
    assert not points and labels == dict(loss=38, gain=910, not_loss=570, unresolved=15)
    assert sum(axis.values()) == 2143 and sum(bool(k) for k in axis.values()) == 116
    for flag, expected in [(False, (86, 909, 8, 16)), (True, (39, 624, 10, 22))]:
        assert tuple(hist[flag, k] for k in ("admitted", "n", "prs", "harm")) == expected
    for g in load("rq1_guards"):
        misses = others = unresolved = 0
        for u, (gm, mx) in orders.items():
            if g["panel"] != "all" and (source[u]["frame"] in "IJKLM") != (g["panel"] == "later"):
                continue
            test = g["rule"]
            alarm = (gm > 1 / 1.1 if test == "mean" else
                     gm > 1 / 1.1 or mx > 1.2 if test == "both" else mx > float(test.split("_")[1]))
            misses += int(bool(slow[u]) and not alarm)
            others += int(not slow[u] and alarm)
            unresolved += int(not slow[u] and alarm and other[u])
        assert [misses, others, unresolved] == [int(g[k]) for k in ("missed", "blocked_other", "blocked_unresolved")]
    # Exhaust the 65,536 subsets for each distinct number of positive positions.
    dist = Counter(len(slow[u]) for u in base if source[u]["frame"] in "IJKLM")
    assert dist == {0: 29, 1: 3, 2: 3, 3: 3, 4: 1}
    count, hits = Counter(), Counter()
    for choice in range(1 << 16):
        k = choice.bit_count()
        count[k] += 1
        for size, freq in dist.items():
            hits[k] += freq * ((choice & ((1 << size) - 1)) != 0)
    keys = load("rq1_coverage")
    assert len(keys) == 17
    for k, t in enumerate(keys):
        assert int(t["k"]) == k and Fraction(t["expected_exact"]) == Fraction(hits[k], count[k])
    assert median(float(q["span"]) for u, q in profiles.items() if slow[u]) > 4.31
    return sum(hist[f, "n"] for f in [False, True])


def later():
    for method, exp in [("ordinary", (22, 76, 5, 6, 14, 10)), ("joint", (16, 71, 16, 2, 12, 9))]:
        def keep(name):
            return [x for x in load(name) if x["method"] == method and x.get("primary", "1") == "1"]
        grid = {(x["pr"], x["index"]): x for x in keep("later_grid_cells")}
        def params(p, i):
            return json.loads(grid[p, i]["parameters"])
        pairs, flip, statuses = {}, set(), Counter()
        for z in keep("rq2_edges"):
            p, a, b = z["pr"], z["a"], z["b"]
            assert set(change(params(p, a), params(p, b))) == {z["coordinate"]}
            ends = [grid[p, a], grid[p, b]]
            opts = []
            for i, v in zip("ab", ends):
                assert z["label_" + i] == v["label"]
                assert all(v[k] == z[i + "_" + k] for k in ("old_us", "new_us", "lo", "hi", "ratio"))
                opts.append((float(v["lo"]) < 1/1.10, float(v["hi"]) > 1.2))
            can = (opts[0][0] and opts[1][1]) or (opts[1][0] and opts[0][1])
            yes = {v["label"] for v in ends} == {"gain", "loss"}
            status = "flip" if yes else "open" if can else "excluded"
            assert z["status"] == status
            pairs[p, frozenset((a, b))] = status
            statuses[status] += 1
            if yes:
                assert ends[0]["label"] == "gain"
                flip.add((p, a, b))
        assert len(pairs) == 103
        with_control = set()
        for row in keep("rq2_controls"):
            p, a, b, c, d = [row[k] for k in ("pr", "a", "b", "c", "d")]
            assert (p, a, b) in flip
            assert change(params(p, a), params(p, b)) == change(params(p, c), params(p, d))
            assert len(change(params(p, a), params(p, c))) == 1
            assert pairs[p, frozenset((c, d))] == row["status"]
            if row["status"] == "excluded":
                with_control.add((p, a, b))
        joined = []
        for x in keep("later_grid_replication"):
            p, base = x["pr"], x["loss_cell"]
            valid = grid[p, base]["label"] == "loss" and any(
                key == p and base in ids and value == "flip" for (key, ids), value in pairs.items())
            assert int(x["one_gain"]) == valid
            if valid:
                joined.append(p)
        assert (*[statuses[k] for k in ("flip", "excluded", "open")], len(with_control), len(joined),
                sum(k not in ("46170", "122970", "144679") for k in joined)) == exp


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    n = panels()
    later()
    print(f"Checked {n} held inputs, 30 screening comparisons, 65,536 subsets,"
          " 103 single-parameter contrasts and the matched controls at both levels.")
