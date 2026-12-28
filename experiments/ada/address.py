"""Pair K2f forecasts. Compare signed percentages on the same stable target workloads."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from statistics import mean

from .primary import BASE, BOARD, PREVIOUS, read, write
from .studies import SIDES, keyed, paired

TARGET = "model arch family held_class positive batch calls rows elements first largest total widest active_max"
METHODS = ("elements", "rows", "calls", "first", "largest", "zero", "any")
PHASES = ("single", "steady")
MARGINS = ("1", "2", "5")


def plans(raw):
    """Check recorded LayerNorm calls, alignment, strides and request order before pairing timings."""
    def cases(path, kind):
        with gzip.open(path, "rt") as f:
            for event in map(json.loads, f):
                if event["kind"] == kind:
                    del event["s"]  # Since process start
                    yield event
    for panel, kind, files, n in (("flat", "case", 18, 240), ("family", "traces", 63, 126)):
        def paths(root):
            return sorted(p.relative_to(root) for p in (root / panel).glob("*.jsonl.gz"))
        names = paths(BASE)
        assert len(names) == files and names == paths(raw)
        count = 0
        for name in names:
            pairs = zip(cases(BASE / name, kind), cases(raw / name, kind), strict=True)
            for index, (old, new) in enumerate(pairs):
                assert old == new, (name, index)
                digest = sha256(json.dumps(old, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                sites = old["plan"]
                count += 1
                yield dict(path=str(name), index=index, model=old["model"], run=old["run"], batch=old["batch"],
                           layout=old.get("layout", "native+packed"), dtype=old.get("dtype", "fp32"),
                           calls=sum(len(sites[k]) for k in ("native", "packed", "sites") if k in sites),
                           requests=" ".join(map(str, old["requests"])), sha256=digest)
        assert count == n


def decision(flag, state):
    if state in ("ineligible", "unstable", "unresolved"):
        return state
    assert state in ("slower", "faster", "inside") and flag in ("0", "1")
    if state == "slower":
        return "hit" if flag == "1" else "miss"
    return "unsupported" if flag == "1" else "clear"


def validate(folder):
    """Recreate rates from disjoint source models, using each target's own old time."""
    source = read(folder / "address_source.csv")
    rates = keyed(folder, "address_rates", ("phase",))
    predictions = keyed(folder, "address_predictions", ("phase", "method", "model", "batch"))
    effects = keyed(folder, "address_effects", ("phase", "method", "model", "batch"))
    assert predictions.keys() == effects.keys()
    assert {r["model"] for r in source}.isdisjoint(r["model"] for r in effects.values())
    for phase in PHASES:
        group = [r for r in source if r["phase"] == phase]
        assert len(group) == 12
        time = sum(float(r["us"]) for r in group)
        for unit in ("calls", "rows", "elements"):
            n = sum(int(r[unit]) for r in group)
            assert isclose(time / n, float(rates[phase,][unit + "_rate"]), rel_tol=1e-12)
    for key, row in effects.items():
        assert predictions[key].items() <= row.items()
        phase, method, _, _ = key
        assert (row["comparable"] == "1") == (row["valid"] == row["stable"] == "1")
        if method != "any":
            unit = "elements" if method in ("first", "largest") else method
            cost = 0. if unit == "zero" else float(rates[phase,][unit + "_rate"]) * int(row[method])
            pct = 100 * cost / float(row["old0"])
            assert isfinite(pct) and isclose(pct, float(row["predicted"]), rel_tol=1e-12)
        for size in MARGINS:
            flag = int(row["calls"]) > 0 if method == "any" else pct > int(size)
            assert row["warn" + size] == str(int(flag))
            assert decision(row["warn" + size], row["outcome" + size]) == row["decision" + size]


def compare(raw, folder, dest):
    write(dest / "address_plans.csv", plans(raw))
    assert (BASE.parent / "address_predictions_frozen.csv").read_bytes() == (
        PREVIOUS / "address_predictions.csv").read_bytes()
    # Source exposure and target geometry must match, even in unexposed controls.
    source = "model family batch phase calls rows elements first largest total widest active_max slots all_slots"
    assert len(list(paired(folder, "address_source", source, "us", 24))) == 24
    for tables in (PREVIOUS, folder):
        validate(tables)
    values = "predicted comparable actual low high warn1 warn2 warn5 outcome1 outcome2 outcome5"
    items = list(paired(folder, "address_effects", TARGET + " phase method", values, 588))
    for r in items:
        r["common"] = int(all(r[side + "comparable"] == "1" for side in SIDES))
        for margin in MARGINS:
            r["frozen_decision" + margin] = decision(r["a100_warn" + margin], r[BOARD + "outcome" + margin])
    summary = []
    for phase in PHASES:
        for method in METHODS:
            for exposed, n in (("1", 22), ("0", 20)):
                rows = [r for r in items if (r["phase"], r["method"], r["positive"]) == (phase, method, exposed)]
                assert len(rows) == len({(r["model"], r["batch"]) for r in rows}) == n
                valid = [r for r in rows if r["common"]]
                for label, pred, obs in (("a100", "a100_", "a100_"), ("frozen_on_ada", "a100_", BOARD),
                                         ("ada", BOARD, BOARD)):
                    score = dict(phase=phase, method=method, positive=exposed, mode=label, n=n, common=len(valid))
                    if method != "any" and valid:
                        score["mae_pp"] = mean(abs(float(r[pred + "predicted"]) - float(r[obs + "actual"]))
                                               for r in valid)
                    for size in MARGINS:
                        counts = Counter(decision(r[pred + "warn" + size], r[obs + "outcome" + size]) for r in valid)
                        assert not {"ineligible", "unstable"} & counts.keys()
                        for state in ("hit", "miss", "unsupported", "clear", "unresolved"):
                            score[state + size] = counts[state]
                    summary.append(score)
    write(dest / "address_transfer.csv", items)
    write(dest / "address_accuracy.csv", summary)
