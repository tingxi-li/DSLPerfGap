"""Read the prefix of every actual run that would be visible by each deadline."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from .report import HERE, RESULTS, read, save
from .schedule import CACHES, POLICIES, filename, plan, read_rows

BUDGETS = ("one", 1, 5, 30)


def limits(tests, budget, harmful):
    """Execute until the last affordable start, without predicting the next duration."""
    started = finished = 0
    paid = 0.0
    alarm = same = invalid = False
    one = budget == "one"
    for row in tests:
        if (one and started) or (not one and paid >= budget):
            break
        started += 1
        paid += row["elapsed_s"]
        if one or paid <= budget:
            finished += 1
        if not row["valid"]:
            invalid = True
            break
        if row["relative"] > 1.20:
            alarm = True
            same = row["confirmed"]
            break
    late = started != finished
    hit = alarm and harmful
    false_alarm = alarm and not harmful
    return dict(budget=budget, started=started, finished=finished, paid_s=paid, overrun=late,
                extra_s=0 if one else max(0.0, paid-budget), invalid=invalid,
                invalid_in_time=invalid and not late, caught=hit and not late, localized=same and not late,
                false_alarm=false_alarm and not late, eventual=hit, localized_final=same,
                eventual_false=false_alarm, missed=harmful and not (hit and not late),
                last_test=tests[started-1]["workload"] if started else None)


def labels(root):
    truth = defaultdict(list)
    for r in read_rows(root / "external_timings.csv"):
        if r["run"] != "0" and r["valid"] == "True":
            truth[r["entry"], r["baseline"], r["index"]].append(float(r["lo"]))
    return {key for key, lower in truth.items() if len(lower) == 2 and min(lower) > 1.2}


def trace(root, job, cache, confirmed, names):
    entry = job["entry"]
    baseline = job["baseline"]
    seq = list(map(int, job["sequence"].split()))
    log = read(root / "budget" / filename(job, cache))
    header = log[1]
    assert header["kind"] == "trace" and header["sequence"] == seq
    assert header["pair"] == int(job["pair"]) and header["cache"] == cache
    assert header["policy"] == job["policy"] and header["entry"] == entry
    assert header["baseline"] == baseline and (header["prior_files"] == 0) == (cache == "fresh")
    assert log[-2]["kind"] == "files" and log[-2]["after"] > 0
    costs = [r for r in log if r["kind"] == "cost"]
    assert [r["index"] for r in costs] == seq
    samples = {r["index"]: r for r in log if r["kind"] == "time"}
    elapsed = 0.0
    for pos, info in enumerate(costs):
        idx = info["index"]
        elapsed += info["elapsed_s"]
        assert abs(info["since_start_s"]-elapsed) < 1.e-6
        assert info["position"] == pos and info["workload"] == names[entry, str(idx)]
        item = dict(**job, cache=cache, position=pos, index=idx, workload=info["workload"],
                    elapsed_s=info["elapsed_s"], cumulative_s=elapsed, prior_files=header["prior_files"],
                    after_files=log[-2]["after"], valid=False,
                    confirmed=pos > 0 and (entry, baseline, str(idx)) in confirmed)
        if idx in samples:
            t = samples[idx]
            y = t["samples"]
            assert t["seed"] == log[0]["seed"] + 100*idx
            assert len(y["target"]) == len(y["direct"]) == 21
            valid = t["valid"]["target"] and (baseline == "direct" or t["valid"].get("compile", False))
            item.update(valid=valid, warm_s=sum(t["setup_s"].values()),
                        intervals_s=sum(sum(v) for v in y.values())/1.e6)
            if valid:
                item["relative"] = median(a/b for a, b in zip(y["target"], y[baseline], strict=True))
        yield item


def tables(root):
    scheduled = read_rows(HERE / "schedule.csv")
    assert scheduled == [{k: str(v) for k, v in job.items()} for job in plan(root)]
    names = {(r["entry"], r["index"]): r["name"] for r in read_rows(HERE / "matrix.csv")}
    harmful = {r["entry"] for r in read_rows(root / "baseline_checks.csv")
               if r["mode"] == "preferred" and r["admit"] == r["harmful"] == "True"}
    truth = labels(root)
    raw, outcomes, summary = [], [], []
    for job in scheduled:
        for cache in CACHES:
            dev, *rest = list(trace(root, job, cache, truth, names))
            raw.extend((dev, *rest))
            bad = job["entry"] in harmful
            assert any(r["confirmed"] for r in rest) == bad
            for b in BUDGETS:
                outcome = limits(rest, b, bad)
                outcomes.append(dict(**job, cache=cache, harmful=bad, dev_s=dev["elapsed_s"],
                                     readmit=dev["valid"] and dev["relative"] <= 1/1.10, **outcome))
    for policy in POLICIES:
        for cache in CACHES:
            for budget in BUDGETS:
                selected = [r for r in outcomes if (r["policy"], r["cache"], r["budget"]) == (policy, cache, budget)]
                keys = ("harmful", "readmit", "dev_s", "started", "finished", "paid_s", "overrun", "extra_s",
                        "invalid", "invalid_in_time", "caught", "localized", "false_alarm", "eventual",
                        "localized_final", "eventual_false", "missed")
                totals = {k: sum(r[k] for r in selected) for k in keys}
                assert len(selected) == len({r["entry"] for r in selected}) == 24
                assert totals["caught"]+totals["missed"] == totals["harmful"]
                assert totals["localized"] <= totals["caught"] <= totals["eventual"]
                assert totals["started"] == totals["finished"] + totals["overrun"]
                summary.append(dict(policy=policy, cache=cache, budget=budget, prs=len(selected), **totals))
    save(root / "ordered_costs.csv", raw)
    save(root / "deadline_prs.csv", outcomes)
    save(root / "deadlines.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    tables(p.parse_args().out)
