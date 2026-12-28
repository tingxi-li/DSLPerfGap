"""Compare the same one-scalar contrasts in the primary held-out panels.

These are pairs of original workload identifiers. Supplemental grids and
measurements that change the code under test are kept in separate tables.
"""
from collections import defaultdict
from itertools import combinations
import json

from .primary import BOARD, PREVIOUS, read, write

SOURCES = ("match_edges", "replication/match_edges", "review_coordinates_pairs")
STATS = ("sensitive", "both_gain", "both_stable_gain", "reversal", "stable_reversal")
SIDES = ("a100_", BOARD)


def differences(a, b, path=""):
    """Compare typed leaves. A change in list length or dict keys is structural."""
    if type(a) is not type(b):
        if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
            yield None
        else:
            yield path, a, b
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            yield None
        else:
            for key in a:
                yield from differences(a[key], b[key], path + "." + key if path else key)
    elif isinstance(a, list):
        if len(a) != len(b):
            yield None
        else:
            for i in range(len(a)):
                yield from differences(a[i], b[i], f"{path}[{i}]")
    elif a != b:
        yield path, a, b


def bounds(x, y):
    # Use a single orientation in both confirmation processes. The simultaneous
    # interval uses order statistics 4 and 28 for both historical families.
    def lower(a, b):
        return min(a["joint_lo1"] / b["joint_hi1"], a["joint_lo2"] / b["joint_hi2"])
    def gain(t):
        hi = max(t["joint_hi1"], t["joint_hi2"])
        return hi <= 1 / 1.1 if t["frame"] in "ABCDEF" else hi < 1 / 1.1
    ab, ba = lower(x, y), lower(y, x)
    bound = max(ab, ba)
    sensitive = bound > 1.20
    label_a, label_b = x["raw_label"], y["raw_label"]
    reversal = {label_a, label_b} == {"gain", "loss"}
    stable = bool(x["joint"] and gain(y) or y["joint"] and gain(x))
    assert not stable or reversal and sensitive
    return dict(label_a=label_a, label_b=label_b, lower=bound,
                certified_higher="a" if ab > 1 else "b" if ba > 1 else "",
                sensitive=int(sensitive), both_gain=int(sensitive and label_a == label_b == "gain"),
                both_stable_gain=int(sensitive and gain(x) and gain(y)),
                reversal=int(reversal), stable_reversal=int(stable))


def catalog(folder, data):
    """Check all unordered pairs, including the ones absent from the original tables."""
    cells = defaultdict(dict)
    for t in data.values():
        if t["selected"] == "1" and t["dev"] == "0" and t["eligible"]:
            group = cells[t["url"]]
            i = int(t["index"])
            assert i not in group
            group[i] = t, json.loads(t["parameters"])
    reported = {}
    for name in SOURCES:
        for r in read(folder / (name + ".csv")):
            if r["dev"] == "1" or r["single"] == "0" or r.get("independent") == "0":
                continue
            key = r["url"], int(r["a"]), int(r["b"])
            assert key not in reported
            reported[key] = r
    out = {}
    for url, inputs in cells.items():
        for i, j in combinations(sorted(inputs), 2):
            (x, a), (y, b) = inputs[i], inputs[j]
            changed = list(differences(a, b))
            if len(changed) != 1 or changed[0] is None:
                continue
            key = url, i, j
            r = reported.pop(key)
            field, left, right = changed[0]
            assert field == r["coordinate"] and [left, right] == [json.loads(r[k]) for k in ("x", "y")]
            assert x["admitted"] == y["admitted"] == int(r["admitted"])
            meta = dict(url=url, frame=x["frame"], pr=x["pr"], a=i, b=j, coordinate=field,
                        dimension=r["dimension"], x=r["x"], y=r["y"], adjacent=r["adjacent"])
            values = bounds(x, y)
            for k in (*STATS, "certified_higher", "lower"):
                assert str(values[k]) == r[k], (key, k, values[k], r[k])
            out[key] = meta, dict(admitted=x["admitted"], **values)
    assert not reported, list(reported)[:3]
    return out


def totals(rows, name):
    for dim in ["any", *sorted({r["dimension"] for r in rows})]:
        selected = [q for q in rows if dim in ("any", q["dimension"])]
        for metric in STATS:
            a, b = ({i for i, q in enumerate(selected) if q[s + metric]} for s in SIDES)
            def direction(v, side):
                return v[side + ("label_a" if "reversal" in metric else "certified_higher")]
            same = {i for i in a & b if direction(selected[i], SIDES[0]) == direction(selected[i], BOARD)}
            yield dict(panel=name, dimension=dim, metric=metric, pairs=len(selected),
                       matched_prs=len({q["url"] for q in selected}), a100=len(a), ada=len(b),
                       both=len(a & b), same_direction=len(same), opposite_direction=len((a & b) - same),
                       a100_prs=len({selected[i]["url"] for i in a}), ada_prs=len({selected[i]["url"] for i in b}),
                       both_prs=len({selected[i]["url"] for i in a & b}))


def compare(previous, current, folder, dest):
    left, right = catalog(PREVIOUS, previous), catalog(folder, current)
    rows = []
    for key, (meta, a) in left.items():
        if key not in right:
            continue
        other, b = right[key]
        assert meta == other, (meta, other)
        row = dict(**meta, frozen=a["admitted"], both_admitted=a["admitted"] * b["admitted"])
        for prefix, values in zip(SIDES, (a, b), strict=True):
            row.update({prefix + k: v for k, v in values.items()})
        rows.append(row)
    write(dest / "held_pairs.csv", rows)
    write(dest / "held_pair_summary.csv",
          (r for panel in ("common", "frozen", "both_admitted")
           for r in totals([t for t in rows if panel == "common" or t[panel]], panel)))

