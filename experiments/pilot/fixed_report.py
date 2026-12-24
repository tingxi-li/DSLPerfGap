"""Static compiler flags on the same PyTorch-source inputs and orders as the primary run."""
from collections import defaultdict

from .external_report import classify
from .probe_report import contrast
from .report import HERE, RESULTS, read, save
from .schedule import read_rows


def measure_entry(root, entry, cases):
    pr = entry.split("/")[1]
    expected = {int(r["index"]): r["name"] for r in cases}
    for i in range(3):
        original = read(root / "external" / f"{pr}-{i}.jsonl.gz")
        current = read(root / "fixed" / f"fixed-{pr}-{i}.jsonl.gz")
        assert original[0]["seed"] == current[0]["seed"]
        assert current[1]["entry"] == entry and current[1]["run"] == i and current[1]["dynamic"] is False
        first = [r["index"] for r in original if r["kind"] == "cost"]
        costs = [r for r in current if r["kind"] == "cost"]
        assert first == [r["index"] for r in costs]
        before = {r["index"]: r for r in original if r["kind"] == "time"}
        after = {r["index"]: r for r in current if r["kind"] == "time"}
        for cost in costs:
            idx = cost["index"]
            assert cost["workload"] == expected[idx]
            row = dict(entry=entry, **contrast(current, cost))
            if idx in after:
                assert before[idx]["seed"] == after[idx]["seed"]
                row["same_order"] = before[idx]["order"] == after[idx]["order"]
            yield row


def tables(root):
    tasks = defaultdict(list)
    for r in read_rows(HERE / "matrix.csv"):
        tasks[r["entry"]].append(r)
    old = {(r["entry"], r["mode"]): r for r in read_rows(root / "baseline_checks.csv")}
    timed = []
    decisions = []
    for entry, cases in tasks.items():
        if cases[0]["source"] != "pytorch" or (entry, "preferred") not in old:
            continue
        rows = list(measure_entry(root, entry, cases))
        timed.extend(rows)
        assert len(rows) == 18
        count = sum(r["valid"] for r in rows)
        eligible = all(r.get("target_valid", False) for r in rows)
        for mode in ("preferred", "direct"):
            base = "compile" if mode == "preferred" and count == 18 else "direct"
            prior = old[entry, mode]
            fields = dict(entry=entry, mode=mode, baseline=base, compiled_ok=count, eligible=eligible,
                          prior_baseline=prior["dev_baseline"], prior_admit=prior["admit"],
                          prior_speedup=prior["speedup"], prior_harmful=prior["harmful"])
            if eligible:
                pairs = {(r["index"], r["run"]): dict(relative=r[base+"_ratio"], lo=r[base+"_lo"],
                                                      wall_s=r["elapsed_s"]) for r in rows}
                decision, _ = classify([dict(r) for r in cases], pairs, 1.10, 1.20)
                fields.update(decision)
            decisions.append(fields)
    save(root / "fixed_tests.csv", timed)
    save(root / "fixed_prs.csv", decisions)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    tables(p.parse_args().out)
