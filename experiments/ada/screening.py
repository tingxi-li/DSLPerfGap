"""Retrospective checks on the first round, keeping all confirmations out of the alarm rules."""
from collections import defaultdict
from fractions import Fraction
from math import comb, isclose
from statistics import geometric_mean

from .primary import PREVIOUS, read, write

CAPS = (1., 1.05, 1.10, 1.15, 1.20, 1.25, 1.5, 2.)


def evidence(x):
    if x["confirmed"]:
        assert min(x["lo1"], x["lo2"]) > 1.2
        return "loss"
    return "excluded" if max(x["hi1"], x["hi2"]) <= 1.2 else "unresolved"


def group(keys, probe, target):
    prs = defaultdict(list)
    for k in keys:
        p, t = probe[k], target[k]
        assert p["eligible"] and t["eligible"]
        assert p["selected"] == t["selected"] == "1" and p["dev"] == t["dev"] == "0"
        assert p["parameters"] == t["parameters"] and p["url"] == t["url"]
        prs[p["url"]].append((p, t))
    return prs


def counts(alarms, loss, unknown):
    """An alert without a confirmation can still be inconclusive."""
    assert len(alarms) == len(loss) == len(unknown) and not any(a and b for a, b in zip(loss, unknown))
    return dict(n=len(loss), confirmed=sum(loss), unresolved=sum(unknown), alerts=sum(alarms),
                missed=sum(x and not y for x, y in zip(loss, alarms)),
                blocked_other=sum(not x and y for x, y in zip(loss, alarms)),
                blocked_unresolved=sum(x and y for x, y in zip(unknown, alarms)))


def assess(tags, pairs):
    """Measure a first-round warning on a device against two validation rounds on a target."""
    rows = []
    for url, tests in pairs.items():
        first = tests[0][0]
        values = [x["ratio0"] for x, _ in tests]
        labels = [evidence(t) for _, t in tests]
        row = dict(**tags, frame=first["frame"], pr=first["pr"], url=url, held=len(tests),
                   speed=1 / geometric_mean(values), worst=max(values), losses=labels.count("loss"),
                   unresolved=labels.count("unresolved"))
        row["mean"] = int(row["speed"] < 1.10)
        for cap in CAPS:
            row[f"item_{cap:.2f}"] = int(row["worst"] > cap)
        row["both"] = row["mean"] | row["item_1.20"]
        rows.append(row)
    totals = []
    for panel in ("all", "early", "later"):
        chosen = [q for q in rows if panel == "all" or (q["frame"] in "IJKLM") == (panel == "later")]
        loss = [bool(q["losses"]) for q in chosen]
        unknown = [not q["losses"] and bool(q["unresolved"]) for q in chosen]
        for name in ("mean", "both", *(f"item_{cap:.2f}" for cap in CAPS)):
            totals.append(dict(**tags, unit="pr", panel=panel, rule=name,
                               **counts([q[name] for q in chosen], loss, unknown)))
        selected = [v for q in chosen for v in pairs[q["url"]]]
        labels = [evidence(v) for _, v in selected]
        for cap in CAPS:
            alarms = [q["ratio0"] > cap for q, _ in selected]
            totals.append(dict(**tags, unit="input", panel=panel, rule=f"item_{cap:.2f}",
                               **counts(alarms, [x == "loss" for x in labels], [x == "unresolved" for x in labels])))
    return rows, totals


def reconcile(folder, rows, totals):
    """Cross-check the local PRs, alert counts, and coverage curve with the closed study's reader."""
    matched = {(r["panel"], r["rule"]): r for r in totals if r["unit"] == "pr"}
    for ref in read(folder / "rq1_guards.csv"):
        row = matched.pop((ref["panel"], ref["rule"]))
        assert int(ref["admitted"]) == row["n"]
        for k in ("confirmed", "unresolved", "missed", "blocked_other", "blocked_unresolved"):
            assert int(ref[k]) == row[k], (k, row)
    assert not matched
    later = [r for r in rows if r["frame"] in "IJKLM"]
    assert later and all(r["held"] == 16 for r in later)
    curve = read(folder / "rq1_coverage.csv")
    assert len(curve) == 17
    for k, line in enumerate(curve):
        assert int(line["k"]) == k and int(line["prs"]) == len(later)
        expected = sum(1 - Fraction(comb(16 - r["losses"], k), comb(16, k)) for r in later)
        assert Fraction(line["expected_exact"]) == expected and isclose(float(line["expected"]), float(expected))


def compare(previous, current, folder, dest):
    frozen = [k for k, v in previous.items() if v["in_denominator"] and current[k]["eligible"]]
    all_rows, scores = [], []
    for src, probe in (("a100", previous), ("ada", current)):
        for dst, target in (("a100", previous), ("ada", current)):
            for cohort in (("own", "frozen") if src == dst else ("frozen",)):
                keys = frozen if cohort == "frozen" else [k for k, v in probe.items() if v["in_denominator"]]
                rows, totals = assess(dict(cohort=cohort, screen=src, validation=dst), group(keys, probe, target))
                if cohort == "own":
                    reconcile(PREVIOUS if src == "a100" else folder, rows, totals)
                all_rows.extend(rows)
                scores.extend(totals)
    write(dest / "screening_prs.csv", all_rows)
    write(dest / "screening_summary.csv", scores)

