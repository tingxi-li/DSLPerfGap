"""Pair LMDeploy #3510 by decode length and by predeclared full-model estimand."""
from itertools import product
from statistics import mean

from experiments.merge.design import read
from experiments.merge.stats import write_csv
from experiments.merge.traffic_design import MEASURES, MODELS, distributions


def index(folder, name, columns, count):
    rows = read(folder / f"traffic_{name}.csv")
    table = {tuple(t[c] for c in columns): t for t in rows}
    assert len(rows) == len(table) == count, (folder, name)
    return table


def exposure(boards):
    """Count coincident local effects with fixed histogram weights, including unusable mass."""
    hist = distributions()
    lengths = {str(n) for values in hist.values() for n in values}
    key = ("model", "trace", "measure", "region")
    flags = ("usable", "loss", "plus2", "gain", "joint_loss", "joint_plus2", "joint_gain")
    cells, totals = {}, {}
    for gpu, folder in boards.items():
        raw = index(folder, "census", ("model", "n"), 15838)
        assert set(raw) == set(product(MODELS, lengths))
        cells[gpu] = {}
        for k, row in raw.items():
            usable = int(row["valid"]) and int(row["stable"])
            states = {"usable": usable}
            for prefix in ("", "joint_"):
                low, high, delta = (float(row[prefix + field]) for field in ("lo", "hi", "delta_lo"))
                assert low <= high
                states[prefix + "loss"] = usable and low > 20
                states[prefix + "plus2"] = usable and low > 20 and delta > 2
                states[prefix + "gain"] = usable and high < 100 * (1 / 1.10 - 1)
            assert all(int(row[k]) == value for k, value in states.items())
            cells[gpu][k] = states
        totals[gpu] = index(folder, "coverage", key, 36)
    for k in product(MODELS, hist, MEASURES, ("all", "short", "long")):
        model, trace, measure, region = k
        weights = {(model, str(n)): x[measure] for n, x in hist[trace].items()
                   if x[measure] and (region == "all" or (region == "short") == (n <= 256))}
        row = dict(zip(key, k), lengths=len(weights), mass=sum(weights.values()))
        for gpu, data in cells.items():
            target = totals[gpu][k]
            assert all(row[field] == int(target[field]) for field in ("lengths", "mass"))
            for field in flags:
                hits = [i for i in weights if data[i][field]]
                assert len(hits) == int(target[field + "_sizes"])
                mass = sum(weights[i] for i in hits)
                assert mass == int(target[field])
                row[gpu + "_" + field] = mass
        for field in flags:
            row["both_" + field] = sum(w for i, w in weights.items() if all(
                data[i][field] for data in cells.values()))
        for label in ("", "joint_"):
            for left, right in (("gain", "loss"), ("loss", "gain")):
                row[label + left + "_to_" + right] = sum(
                    w for i, w in weights.items() if cells["a100"][i][label + left]
                    and cells["h100_pcie"][i][label + right])
        yield row


def impact(boards):
    """Recheck both confirmation processes and denominators before joining full effects."""
    key = ("model", "trace", "measure", "arm")
    estimates = {b: index(p, "impact", key, 40) for b, p in boards.items()}
    runs = {b: index(p, "runs", (*key, "run", "base"), 240) for b, p in boards.items()}
    measures = (*MEASURES, "step_minus_flat", "first_minus_step")
    for k in product(MODELS, ("code", "conv"), measures, ("new", "restore")):
        row = dict(zip(key, k))
        for b, table in estimates.items():
            t = table[k]
            values = [runs[b][*k, str(r), base] for r, base in product(range(3), ("old", "aa"))]
            valid = min(int(v["valid"]) for v in values)
            held = [v for v in values if v["run"] != "0"]
            stable = min(int(v["stable"]) for v in held)
            low = min(float(v["lo"]) for v in held)
            high = max(float(v["hi"]) for v in held)
            point = mean(float(v["pct"]) for v in held if v["base"] == "old")
            assert low <= high and (valid, stable) == (int(t["valid"]), int(t["stable"]))
            assert (low, high, point) == tuple(float(t[c]) for c in ("lo", "hi", "pct"))
            for cutoff, name in ((1, "classification"), (2, "at2")):
                decision = ("invalid" if not valid else "unstable" if not stable else
                            "loss" if low > cutoff else "gain" if high < -cutoff else
                            "bounded" if -cutoff <= low and high <= cutoff else "unresolved")
                assert t[name] == decision
            for field in ("valid", "stable", "pct", "lo", "hi", "classification", "at2"):
                row[b + "_" + field] = t[field]
        yield row


def traffic(a100, h100, temp):
    for name, generate in (("traffic_exposure", exposure), ("traffic_impact", impact)):
        rows = list(generate({"a100": a100, "h100_pcie": h100}))
        target = temp / (name + ".csv")
        write_csv(target, rows)
        print(name, len(rows), "paired estimates")
        yield target, target.name
