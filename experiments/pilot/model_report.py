"""Apply practical budgets and stricter numerical gates to the held-out replays."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from .assets import MODELS
from .report import RESULTS, read, save, ratio, stats

PHASES = ("random", "replay", "module", "random_evict", "replay_evict")


def timing_cost(folder):
    for model in MODELS:
        for i in range(2):
            rows = read(folder / f"{model}{i}.jsonl.gz")
            for site in (r for r in rows if r["kind"] == "site"):
                label = {k: site[k] for k in ("model", "run", "site", "tokens")}
                group = [r for r in rows if all(r.get(k) == v for k, v in label.items())]
                t = [r for r in group if r["kind"] == "time"]
                costs = dict(**label,
                             collect_s=sum(r["wall_s"] for r in group if r["kind"] == "collect"))
                for phase in ("op", "module", "full"):
                    info = [r for r in group if r["kind"] == "setup" and r["phase"] == phase]
                    costs[f"{phase}_setup_s"] = sum(r["warm_s"] + r["capture_s"] for r in info)
                for phase in sorted({r["phase"] for r in t}):
                    samples = [r for r in t if r["phase"] == phase]
                    costs[phase+"_s"] = sum(r["wall_s"] for r in samples)
                    costs[phase+"_events_s"] = sum(sum(v) * r["inner"]/1e6
                                                   for r in samples for v in r["samples"].values())
                yield costs


def rows(folder, name):
    with (folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def deployments(folder):
    """Re-apply eligibility without reusing held-out performance in the selector."""
    cols = ("model", "run", "site", "tokens")

    def key(r):
        return tuple(r[k] for k in cols)
    arms, times, strict = defaultdict(dict), defaultdict(dict), defaultdict(lambda: True)
    for r in rows(folder, "model_arms"):
        arms[key(r)][r["arm"]] = r
    # At an exact decimal threshold the rounded CSV ratio can differ
    # from the product comparison in the original selector. Use raw scores.
    for model in MODELS:
        for i in (0, 1):
            for row in read(folder / f"{model}{i}.jsonl.gz"):
                if row["kind"] == "choice":
                    k = tuple(str(row[c]) for c in cols)
                    times[k, row["phase"]] = row["scores"]
    for r in rows(folder, "correctness"):
        strict[key(r), r["split"], r["arm"]] &= r["strict"] == r["n"]
    for r in rows(folder, "choices"):
        k = key(r)
        candidates = arms[k]
        for tolerance in ("protocol", "strict"):
            def valid(arm, split):
                base = candidates[arm]["eligible" if split == "select" else "held_ok"] == "True"
                return base and (tolerance == "protocol" or strict[k, split, arm])
            eligible = [a for a in candidates if valid(a, "select")]
            assert eligible[0] == "inc"
            values = times[k, r["phase"]]
            winner = min(eligible, key=values.get)
            if tolerance == "protocol":
                assert winner == r["pick"]
            best = min(float(candidates[a]["full_us"]) for a in eligible if valid(a, "test"))
            for gate in (1.0, 1.1, 1.25):
                gain = values["inc"]/values[winner]
                pick = winner if values["inc"] >= gate*values[winner] else "inc"
                if gate == 1.1 and tolerance == "protocol":
                    assert pick == r["threshold_pick"]
                item = candidates[pick]
                passed = valid(pick, "test")
                fields = ("relative", "lo", "hi", "module_ratio", "module_lo", "module_hi",
                          "aa", "aa_lo", "aa_hi")
                yield dict(zip(cols, k), phase=r["phase"], tolerance=tolerance, gate=gate, pick=pick,
                           winner=winner, gain=gain, admitted=pick != "inc", held_ok=passed,
                           candidates=len(eligible), regret=float(item["full_us"])/best-1 if passed else None,
                           **{j: float(item[j]) for j in fields})


def summary(decisions):
    groups = defaultdict(lambda: defaultdict(list))
    for item in decisions:
        if item["phase"] not in PHASES:
            continue
        group = item["tolerance"], item["gate"], item["phase"]
        groups[group][item["model"], item["site"], item["tokens"]].append(item)
    for (tolerance, gate, phase), pairs in groups.items():
        assert len(pairs) == 16 and all(len(v) == 2 for v in pairs.values())
        trials = [x for p in pairs.values() for x in p]
        admitted = [x for x in trials if x["admitted"]]
        valid = [x for x in admitted if x["held_ok"]]
        for budget in (.005, .01, .02):
            def aa_ok(x):
                return x["aa_lo"] >= 1-budget and x["aa_hi"] <= 1+budget

            def confirmed(x):
                return x["admitted"] and x["held_ok"] and aa_ok(x) and x["lo"] > 1+budget
            both = [p for p in pairs.values() if all(x["admitted"] for x in p)]
            yield dict(tolerance=tolerance, gate=gate, phase=phase, budget=budget,
                       trials=len(trials), admitted=len(admitted), failed=len(admitted)-len(valid),
                       aa_outside=sum(not aa_ok(x) for x in admitted),
                       above=sum(confirmed(x) for x in valid),
                       below=sum(x["hi"] < 1+budget and aa_ok(x) for x in valid),
                       within_band=sum(x["lo"] >= 1-budget and x["hi"] <= 1+budget and aa_ok(x)
                                       for x in valid),
                       improved=sum(x["hi"] < 1-budget and aa_ok(x) for x in valid),
                       both_admit=len(both),
                       same_pick_both=sum(p[0]["pick"] == p[1]["pick"] for p in both),
                       confirmed_both=sum(all(confirmed(x) for x in p) for p in both),
                       median_module=median(x["module_ratio"] for x in valid) if valid else None,
                       median_full=median(x["relative"] for x in valid) if valid else None,
                       min_full=min((x["relative"] for x in valid), default=None),
                       max_full=max((x["relative"] for x in valid), default=None),
                       median_regret=median(x["regret"] for x in trials if x["held_ok"]),
                       max_regret=max(x["regret"] for x in trials if x["held_ok"]))


def agreement(decisions):
    data = defaultdict(dict)
    for r in decisions:
        if r["tolerance"] != "protocol" or r["phase"] not in PHASES:
            continue
        data[r["gate"], r["site"], r["phase"]][r["run"], r["model"], r["tokens"]] = r
    for gate in (1., 1.1, 1.25):
        for site in ("swiglu", "gather"):
            for a, b in combinations(PHASES, 2):
                left, right = data[gate, site, a], data[gate, site, b]
                assert left.keys() == right.keys() and len(left) == 16
                yield dict(gate=gate, site=site, first=a, second=b, trials=len(left),
                           different=sum(left[k]["pick"] != right[k]["pick"] for k in left),
                           first_only=sum(left[k]["admitted"] and not right[k]["admitted"] for k in left),
                           second_only=sum(right[k]["admitted"] and not left[k]["admitted"] for k in left))


def locality(folder):
    for i in range(2):
        file = folder / f"locality{i}.jsonl.gz"
        if not file.exists():
            continue
        group = defaultdict(list)
        counts = defaultdict(list)
        for r in read(file):
            if r["kind"] not in ("time", "check"):
                continue
            key = r["model"], r["tokens"], r["distribution"]
            if r["kind"] == "check":
                assert len(r["exact"]) == 6
                counts[key].append(r["unique"])
            else:
                group[key, r["phase"]].append(r)
        for (key, prep), t in group.items():
            model, tokens, distribution = key
            assert [r["request"] for r in t] == list(range(6))
            values = stats(t)
            real = stats(group[(model, tokens, "real"), prep])
            shuffled = stats(group[(model, tokens, "permuted"), prep])
            if distribution in ("balanced", "remap", "permuted"):
                assert counts[key] == counts[model, tokens, "real"]
            for arm, x in values.items():
                rel, lo, hi = ratio(x, real[arm])
                yield dict(model=model, run=i, tokens=tokens, phase=prep, distribution=distribution,
                           arm=arm, median_unique=median(counts[key]), us=median(x),
                           vs_real=rel, lo=lo, hi=hi, vs_shuffle=np.median(x/shuffled[arm]),
                           vs_inc=np.median(x/values["inc"]))


def precision(folder):
    summary, tests = [], []
    for i in range(2):
        path = folder / f"rounding{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        for arm in ("inc", "fused", "rounded", "precise"):
            count = [r for r in rows if r["kind"] == "enumerate" and r["arm"] == arm]
            assert len(count) == 16
            tests.append(dict(run=i, arm=arm, silu_inputs=count[0]["size"],
                              silu_wrong=count[0]["mismatch"], random_inputs=sum(x["size"] for x in count[1:]),
                              random_wrong=sum(x["mismatch"] for x in count[1:])))
        for name in MODELS:
            for size in ((128, 2048, 8192) if name == "qwen" else (128, 2048)):
                for phase in ("op", "module", "full"):
                    eligible = [r for r in rows if r.get("phase") == phase and r["tokens"] == size
                                and r["model"] == name]
                    times = [r for r in eligible if r["kind"] == "time"]
                    assert len(times) == 7
                    results = stats(times)
                    for arm, x in results.items():
                        checks = [r for r in eligible if r["kind"] == "check" and r["arm"] == arm]
                        assert len(checks) == len(times)
                        rel, lo, hi = ratio(x, results["inc"])
                        summary.append(dict(model=name, run=i, tokens=size, phase=phase, arm=arm,
                                            us=median(x), relative=rel, lo=lo, hi=hi,
                                            n=len(checks), exact=sum(t["exact"] for t in checks),
                                            bitwise=sum(t["same_bits"] for t in checks),
                                            strict=sum(t["strict"] for t in checks),
                                            max_abs=max(t["max_abs"] for t in checks),
                                            rel_l2=max(t["rel_l2"] for t in checks)))
    if tests:
        save(folder / "rounding.csv", summary)
        save(folder / "fp16_sweep.csv", tests)


def tables(root):
    choices = list(deployments(root))
    save(root / "deployments.csv", choices)
    save(root / "model_summary.csv", list(summary(choices)))
    save(root / "agreement.csv", list(agreement(choices)))
    save(root / "measurement_costs.csv", list(timing_cost(root)))
    precision(root)
    loc = list(locality(root))
    if loc:
        save(root / "locality.csv", loc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    tables(cli.parse_args().out)
