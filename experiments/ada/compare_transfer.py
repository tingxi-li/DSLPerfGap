"""Pair the registered RQ2 transfer tests and native workload ratios across boards."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .primary import read, write

ORIGINAL = Path(__file__).resolve().parents[1] / "transfer/results/tables"
HERE = Path(__file__).resolve().parent / "results"
PRIMARY = "gpu1"
REPLICAS = ("gpu0", "gpu1", "gpu2", "gpu3")
TESTS = ("component", "native_direction", "native_prediction", "reversal")
IDS = ("case", "family", "stratum", "repo", "pr", "extra", "fresh", "pair", "a", "b", "ma", "la",
       "mb", "lb", "scope", "method", "absolute")
INPUT = ("case", "index", "panel", "m", "length", "extent", "scope")
STATES = ("support", "refute", "unresolved", "invalid")


def restrict(row, columns):
    return {k: row[k] for k in columns}


def index(path, columns):
    rows = read(path)
    mapping = {tuple(row[k] for k in columns): row for row in rows}
    assert len(rows) == len(mapping)
    return mapping


def paired(paths, table, keys):
    data = {board: index(path / (table + ".csv"), keys) for board, path in paths.items()}
    assert all(set(d) == set(data["a100"]) for d in data.values()), (table, keys)
    return [{b: d[key] for b, d in data.items()} for key in data["a100"]]


def compare(root, dest):
    paths = {"a100": ORIGINAL, **{name: root / name / "tables" for name in REPLICAS}}
    scope = {row["case"]: row for row in read(ORIGINAL / "scope.csv")}
    main = {case for case, r in scope.items() if r["eligible_for_prediction"] == "1"}
    assert len(main) == 9 and set(scope) - main == {"goai", "flash"}
    for directory in paths.values():
        assert scope == {q["case"]: q for q in read(directory / "scope.csv")}
    cases = paired(paths, "primary", IDS)
    assert len(cases) == 11
    decisions = []
    for pair in cases:
        row = pair["a100"]
        assert (row["scope"], row["method"], row["absolute"]) == ("evict", "joint", "0")
        for test in TESTS:
            labels = {b: r[test] for b, r in pair.items()}
            decisions.append(dict(case=row["case"], role=scope[row["case"]]["role"], test=test, **labels,
                                  changed=int(labels[PRIMARY] != labels["a100"]),
                                  ada_unanimous=int(len({labels[b] for b in REPLICAS}) == 1)))
    write(dest / "transfer_labels.csv", decisions)
    summary = []
    seen = set()
    for board, directory in paths.items():
        official = {r["test"]: r for r in read(directory / "transfer.csv")
                    if (r["pair"], r["scope"], r["method"], r["absolute"], r["group"])
                    == ("primary", "evict", "joint", "0", "extra")}
        runs = read(directory / "runs.csv")
        uid, = {r["uuid"] if board != "a100" else r.get("uuid", "") for r in runs}
        assert uid not in seen and len(runs) == 44
        seen.add(uid)
        assert sum(int(r["samples"]) for r in runs) == 250914
        for test in TESTS:
            values = {q["case"]: q[board] for q in decisions if q["case"] in main and q["test"] == test}
            counts = Counter(values.values())
            ref = official[test]
            assert set(values) == set(ref["cases"].split()) == main and set(counts) <= set(STATES)
            assert all(int(ref[k]) == counts[k] for k in STATES)
            summary.append(dict(board=board, uuid=uid, primary_replica=int(board == PRIMARY), test=test, n=len(main),
                                **{k: counts[k] for k in STATES},
                                supported=" ".join(case for case, label in values.items() if label == "support")))
    write(dest / "transfer_summary.csv", summary)
    paired_inputs = paired(paths, "settings", INPUT)
    assert len(paired_inputs) == 342
    rows = []
    for pair in paired_inputs:
        row = pair["a100"]
        rec = dict(**restrict(row, INPUT), role=scope[row["case"]]["role"])
        for b, r in pair.items():
            for field in ("valid", "new/base", "new/base_lo", "new/base_hi", "new/base_state"):
                rec[b + "_" + field.replace("new/base", "ratio")] = r[field]
        if rec["a100_valid"] == rec[PRIMARY + "_valid"] == "1":
            rec["ada_ratio_over_a100_ratio"] = float(rec[PRIMARY + "_ratio"]) / float(rec["a100_ratio"])
        rec["ada_unanimous"] = int(len({rec[b + "_ratio_state"] for b in REPLICAS}) == 1)
        rows.append(rec)
    write(dest / "transfer_inputs.csv", rows)
    groups = Counter((r["scope"], r["a100_ratio_state"], r[PRIMARY + "_ratio_state"]) for r in rows)
    write(dest / "transfer_transitions.csv", [dict(scope=s, a100=u, gpu1=v, inputs=n)
                                              for (s, u, v), n in sorted(groups.items())])
    print("Verified paired transfer cases", len(cases), "settings", len(rows), "primary GPU", PRIMARY)
    print("Changed labels", [(r["case"], r["test"], r["a100"], r[PRIMARY]) for r in decisions if r["changed"]])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "transfer")
    p.add_argument("--out", type=Path, default=HERE / "tables")
    args = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    compare(args.root, args.out)
