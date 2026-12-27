"""Build process-level contrasts and adjudicate the two frozen mechanism tests."""
from collections import defaultdict
from fractions import Fraction as F
from statistics import mean, median

from .build import RESULTS
from .mapping_design import (BLOCKS, LANE, PRS, PROCESSES, SCOPES, arms, config,
                             design, edges)
from .mapping_suite import checked, select
from .stats import lower_rank, write_csv

RANKS = {"ordinary": 11, "sign": 10, "joint": 3}
GAIN = F(10, 11)
LOSS = F(6, 5)
assert lower_rank(31, 200000) == RANKS["joint"] and lower_rank(31, 2) == RANKS["sign"]


def comparisons(pr):
    # (numerator, denominator). Retain both independent captures of the parent.
    common = dict(duplicate=[("aa", "old")], historical=[("new", "old"), ("new", "aa")])
    if pr in LANE:
        return dict(**common, wide=[("w32", "w1")], narrow=[("w4", "w32")],
                    intermediate=[("w4", "w1")], one_vs_new=[("w1", "new")],
                    wide_vs_new=[("w32", "new")])
    return dict(**common, split=[("y32", "y2")], middle=[("y8", "y2")],
                sham=[("idle", "y2")], extra=[("y32", "idle")],
                two_vs_parent=[("y2", "old"), ("y2", "aa")],
                full_vs_parent=[("y32", "old"), ("y32", "aa")],
                full_vs_new=[("y32", "new")])


def to_ticks(xs):
    assert len(xs) == BLOCKS
    v = [round(x * 1_000_000) for x in xs]
    assert all(y > 0 and x == y / 1_000_000 for x, y in zip(xs, v, strict=True))
    return v


def stable(x):
    quot = median(F(u, v) for u, v in zip(x["aa"], x["old"], strict=True))
    gap = median(u - v for u, v in zip(x["aa"], x["old"], strict=True))
    return F(20, 21) <= quot <= F(21, 20) or abs(gap) < 2_000_000


def samples(a, b, num, den):
    x, y = a[den], a[num]
    if b is None:
        ratio = [F(v, u) for u, v in zip(x, y, strict=True)]
        gap = [F(v - u, 1_000_000) for u, v in zip(x, y, strict=True)]
    else:
        z, w = b[den], b[num]
        ratio = [F(u * t, v * s) for u, v, s, t in zip(x, y, z, w, strict=True)]
        gap = [F((t - s) - (v - u), 1_000_000) for u, v, s, t in zip(x, y, z, w, strict=True)]
    return sorted(ratio), sorted(gap)


def label(lo, hi, ok):
    if not ok:
        return "unstable"
    if hi < GAIN:
        return "gain"
    if lo > LOSS:
        return "loss"
    if lo > GAIN and hi < 1 / GAIN:
        return "inside"
    return "open"


def summarize(x, ok, method):
    k = RANKS[method]
    z = dict(stable=int(ok))
    for pos, name, tag in ((0, "ratio", ""), (1, "delta", "d")):
        for r in range(3):
            z[name + str(r)] = mean(v[pos][15] for v in x[r])
        z[name] = (z[name + "1"] + z[name + "2"]) / 2
        z[tag + "lo"] = min(v[pos][k-1] for r in (1, 2) for v in x[r])
        z[tag + "hi"] = max(v[pos][-k] for r in (1, 2) for v in x[r])
    z["label"] = label(z["lo"], z["hi"], ok)
    z["sign"] = "unstable" if not ok else "lower" if z["hi"] < 1 else "higher" if z["lo"] > 1 else "open"
    z["plus2"] = int(ok and z["dlo"] > 2)
    z["minus2"] = int(ok and z["dhi"] < -2)
    return z


def decide(v, direction, bound):
    if not v["stable"]:
        return "unstable"
    if direction == "above":
        return "support" if v["lo"] > bound else "refute" if v["hi"] <= bound else "open"
    assert direction == "below"
    return "support" if v["hi"] < bound else "refute" if v["lo"] >= bound else "open"


def joint(statuses):
    if any(x in ("unavailable", "unstable", "no_movement") for x in statuses):
        return "unresolved"
    if "refute" in statuses:
        return "refute"
    return "support" if all(x == "support" for x in statuses) else "unresolved"


def turns(e, stats, probe, method, scope):
    pr, a, b = e["pr"], e["a"], e["b"]
    left, right = stats["cell", a], stats["cell", b]
    changes = stats["pair", e["pair"]]
    outward = pr in (43354, 11053)
    row = dict(**e, method=method, scope=scope,
               native_a=left["historical"]["label"], native_b=right["historical"]["label"],
               native_I=changes["historical"]["ratio"],
               native_I_lo=changes["historical"]["lo"], native_I_hi=changes["historical"]["hi"],
               native_I_pred=decide(changes["historical"], "above" if outward else "below",
                                    LOSS if outward else 1 / LOSS))
    pair = (row["native_a"], row["native_b"])
    row.update(reversal=int(set(pair) == {"gain", "loss"}),
               direction_pred="not_predicted" if pr == 6998 else
                   ("observed" if pair == (("gain", "loss") if outward else ("loss", "gain")) else "not_confirmed"))
    predictions = []
    if pr in LANE:
        tests = {"wide_B": (right["wide"], "above", LOSS), "narrow_B": (right["narrow"], "below", GAIN),
                 "I": (changes["wide"], "above", LOSS), "Q": (changes["narrow"], "below", GAIN)}
        effect = "narrow"
        # Each trace already passed the exact predicted pattern check.
        met = all(probe[r][i, k]["useful_blocks"] == 512 for r in (1, 2) for i in (a, b)
                  for k in ("w1", "w32", "w4"))
        if e["role"] in ("primary", "secondary"):
            met &= all(probe[r][a, "w32"]["participants"] == 512 * 256 and
                       probe[r][b, "w32"]["participants"] == 512 * 8 and
                       probe[r][b, "w1"]["participants"] == 512 * 256 for r in (1, 2))
    else:
        tests = {"split_B": (right["split"], "below", GAIN), "extra_B": (right["extra"], "below", GAIN),
                 "Q": (changes["split"], "below", GAIN)}
        effect = "split"
        met = all(probe[r][b, "y32"]["useful_sms"] >= 2 * probe[r][b, "y2"]["useful_sms"] and
                  all(probe[r][a, k]["useful_sms"] >= 0.9 * 108 for k in ("y2", "y32"))
                  for r in (1, 2))
        row["idle_alone"] = right["sham"]["label"]
    for k, (v, direction, bound) in tests.items():
        decision = decide(v, direction, bound)
        predictions.append(decision)
        row.update({k: v["ratio"], k + "_lo": v["lo"], k + "_hi": v["hi"],
                    k + "_pred": decision, k + "_sign": v["sign"]})
    for tag, value in (("a", left[effect]), ("b", right[effect])):
        for k in ("ratio", "lo", "hi", "delta", "dlo", "dhi", "sign", "minus2"):
            row[tag + "_" + k] = value[k]
    row["saves_b"] = int(right[effect]["stable"] and right[effect]["dhi"] < 0)
    row["costs_a"] = int(left[effect]["stable"] and left[effect]["dlo"] > 0)
    # The impact on B, on A, and on the interaction can differ. Keep all three.
    before, after = (("wide", "intermediate") if pr in LANE else ("two_vs_parent", "full_vs_parent"))
    for tag, test in (("before", before), ("after", after)):
        for k in ("ratio", "lo", "hi"):
            row[tag + "_I_" + k] = changes[test][k]
    u, v = changes[before]["ratio"], changes[after]["ratio"]
    row["toward_one"] = int(max(u, 1 / u) > max(v, 1 / v))
    row["target"] = "verified" if met else "no_movement"
    if any(not g["historical"]["stable"] for g in (left, right)):
        predictions.append("unstable")
    if not met:
        predictions.append("no_movement")
    # Do not apply primary A/B predictions to the other (different-axis) scans.
    if e["role"] == "scale":
        row = {k: v for k, v in row.items() if not k.endswith("_pred") and k != "target"}
    else:
        row["result"] = joint(predictions)
    return row


def serialize(x):
    return {k: float(v) if isinstance(v, F) else v for k, v in x.items()}


def tables(root=RESULTS):
    report = defaultdict(list)
    tails = 0
    for pr in PRS:
        settings = design(pr)
        probe = {}
        measured = {}
        for r in PROCESSES:
            setups, probe[r], raw = checked(pr, r, root)
            for t in settings:
                i = t["index"]
                for a in arms(pr):
                    v = setups[i]
                    km = select(t, a, v["nodes"][a])
                    p = probe[r].get((i, a))
                    base = dict(**t, run=r, arm=a, grid_x=km["grid"][0], grid_y=km["grid"][1],
                                block_x=km["block"][0], block_y=km["block"][1], kernel=km["kernel"],
                                shared=km["shared"], nodes=len(v["nodes"][a]), result=v["reference"])
                    if p is not None:
                        info = config(t, a)
                        base.update(useful_blocks=p["useful_blocks"], useful_sms=p["useful_sms"],
                                    threads=p["participants"], elements=p["elements"], per_thread=info["loop"],
                                    fraction=p["participants"] / (256 * km["grid"][0] * km["grid"][1]))
                    report["execution"].append(base)
                for scope, seq in raw.items():
                    z = {a: to_ticks(seq[f"{i}:{a}"]) for a in arms(pr)}
                    measured[scope, i, r] = z
                    report["times"].append(dict(**t, scope=scope, run=r, stable=int(stable(z)),
                                               **{k: median(v)/1_000_000 for k, v in z.items()}))
        for scope in SCOPES:
            stats = {m: {} for m in RANKS}
            for kind, specs in (("cell", settings), ("pair", edges(pr))):
                for t in specs:
                    i = t["a"] if kind == "pair" else t["index"]
                    j = t.get("b")
                    unit = (kind, t["pair"] if kind == "pair" else i)
                    x = [measured[scope, i, r] for r in range(3)]
                    y = [measured[scope, j, r] for r in range(3)] if j is not None else [None] * 3
                    ok = all(stable(x[r]) and (y[r] is None or stable(y[r])) for r in (1, 2))
                    for method in RANKS:
                        stats[method][unit] = {}
                    for test, refs in comparisons(pr).items():
                        # Two processes, two tails, ratio and gap. All tests are counted.
                        tails += 8 * len(refs)
                        measurements = [[samples(v, w, *ref) for ref in refs] for v, w in zip(x, y, strict=True)]
                        for method in RANKS:
                            v = summarize(measurements, ok, method)
                            stats[method][unit][test] = v
                            report["effects"].append(serialize(dict(**t, kind=kind, test=test, scope=scope,
                                                                    method=method, **v)))
            for method in RANKS:
                for e in edges(pr):
                    report["predictions"].append(serialize(turns(e, stats[method], probe, method, scope)))
    assert tails <= 200000, tails
    for z in report["predictions"]:
        if z["role"] != "primary":
            continue
        report["primary"].append(z)
        if z["scope"] == "evict" and z["method"] == "ordinary":
            print("PR", z["pr"], z["native_a"], z["native_b"], z["result"], z["Q"])
    print(tails, "one-sided tails")
    return report


def main():
    for name, rows in tables().items():
        write_csv(RESULTS / "tables" / f"mapping_{name}.csv", rows)


if __name__ == "__main__":
    main()
