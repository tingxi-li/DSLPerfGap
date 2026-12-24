"""PR-level screening decisions and retrospective cost-bounded policy comparisons."""
import argparse
import csv
import statistics
from collections import defaultdict
from itertools import permutations

from .report import HERE, RESULTS, Path, ratio, read, save


def aggregate(root):
    with (HERE / "matrix.csv").open() as f:
        matrix = list(csv.DictReader(f))
    all_data, by_pr = defaultdict(dict), defaultdict(list)
    measurements, failures, efforts = [], [], []
    for case in matrix:
        by_pr[case["entry"]].append(case)
    for entry, cases in by_pr.items():
        for i in range(3):
            path = root / "external" / f"{entry.split('/')[1]}-{i}.jsonl.gz"
            rows = read(path)
            assert rows[1]["entry"] == entry and rows[1]["run"] == i
            by_idx = defaultdict(dict)
            for r in rows:
                if "index" in r:
                    by_idx[r["index"]][r["kind"]] = r
            for case in cases:
                idx = int(case["index"])
                info = by_idx[idx]
                cost = info["cost"]["elapsed_s"]
                key = dict(entry=entry, index=idx, workload=case["name"], run=i)
                effort = dict(**key, development=case["size_rank"] == "0",
                              elapsed_s=cost, recorded="time" in info, peak_bytes=info["cost"]["allocated"])
                efforts.append(effort)
                if "failed" in info:
                    failures.append(dict(**key, arm="pair", reason=info["failed"]["error"]))
                    continue
                data = info["time"]
                assert data["workload"] == case["name"]
                assert data["hw"]["other"] == 0
                x = data["samples"]
                assert len(x["target"]) == len(x["direct"]) == 21
                effort.update(arms=len(x), setup_s=sum(data["setup_s"].values()),
                              intervals_s=sum(sum(v) for v in x.values())/1e6,
                              target_pass=data["valid"]["target"],
                              compiled_pass=data["valid"].get("compile"))
                for arm, ok in data["valid"].items():
                    if not ok or arm not in x:
                        reason = info.get("unavailable", {}).get("error", "numerical check")
                        failures.append(dict(**key, arm=arm, reason=reason))
                for base in ("direct", "compile"):
                    if base not in x:
                        continue
                    med, lo, hi = ratio(x["target"], x[base])
                    ok = data["valid"]["target"] and (base == "direct" or data["valid"]["compile"])
                    row = dict(**key, baseline=base, valid=ok, relative=med, lo=lo, hi=hi,
                               before_us=statistics.median(x[base]), after_us=statistics.median(x["target"]),
                               wall_s=cost, warm_s=sum(data["setup_s"].values()),
                               device_us=sum(sum(v) for v in x.values()))
                    measurements.append(row)
                    if ok:
                        all_data[entry, base][idx, i] = row
    save(root / "external_costs.csv", efforts)
    save(root / "external_timings.csv", measurements)
    save(root / "external_failures.csv", failures)
    return by_pr, all_data


def sensitivity(root, tasks, data):
    """Exploratory comparisons, kept separate from the fixed primary analysis."""
    with (root / "published_h100.csv").open() as f:
        published = {(r["entry"], int(r["index"])): r for r in csv.DictReader(f)}
    coverage, alternatives, projects = [], [], defaultdict(list)
    for entry, matrix in tasks.items():
        project = entry.split("/")[0]
        direct, compiled = data[entry, "direct"], data[entry, "compile"]
        target_ok = len(direct) == 18
        kind = "compile" if len(compiled) == 18 else "direct"
        old = [published[entry, int(m["index"])] for m in matrix]
        h100 = [float(r["relative"]) for r in old if r["relative"] and r["passed"] == "True"]
        item = dict(entry=entry, project=project, source=matrix[0]["source"],
                    direct_valid=len(direct), compiled_valid=len(compiled),
                    eligible=target_ok, baseline=kind if target_ok else None,
                    h100_valid=len(h100), h100_source=old[0]["baseline"],
                    h100_admit=h100[0] <= 1/1.10 if len(h100) == 6 else None,
                    h100_worst=max(h100[1:]) if len(h100) == 6 else None)
        coverage.append(item)
        if not target_ok:
            continue
        # Freeze the lower median source in run 0 for each workload.
        # Compile eligibility still requires the complete matrix.
        fastest, count = {}, 0
        for m in matrix:
            idx = int(m["index"])
            prefer = kind == "compile" and compiled[idx, 0]["before_us"] < direct[idx, 0]["before_us"]
            picked = compiled if prefer else direct
            count += prefer
            for i in (0, 1, 2):
                fastest[idx, i] = picked[idx, i]
        variants = [("preferred", data[entry, kind]), ("direct", direct), ("fastest", fastest)]
        for mode, records in variants:
            pr, _ = classify([dict(m) for m in matrix], records, 1.10, 1.20)
            pr.update(mode=mode, project=project,
                      dev_baseline=records[int(matrix[0]["index"]), 0]["baseline"],
                      compiled_tests=count if mode == "fastest" else 6*int(mode == "preferred" and kind == "compile"),
                      stable_harm=pr["admit"] and pr["harmful"] and pr["repeat_admit"])
            alternatives.append(pr)
            projects[mode, project].append(pr)
            if mode == "preferred":
                item.update(admit=pr["admit"], repeat=pr["repeat_admit"],
                            harmful=pr["harmful"], worst=pr["worst"])
    save(root / "external_coverage.csv", coverage)
    save(root / "baseline_checks.csv", alternatives)
    summary = []
    for (mode, name), group in projects.items():
        admitted = [r for r in group if r["admit"]]
        summary.append(dict(mode=mode, project=name, eligible=len(group), admitted=len(admitted),
                            repeat=sum(p["repeat_admit"] for p in admitted),
                            harmful=sum(p["harmful"] for p in admitted),
                            stable_harm=sum(p["stable_harm"] for p in admitted)))
    save(root / "projects.csv", summary)


def random_distribution(root, alerts):
    """Exact random-policy outcome distributions conditional on the measured cases."""
    summary = []
    for budget in ("one", 1, 5, 30):
        rows = [r for r in alerts if r["budget"] == budget and r["policy"] == "random"]
        for outcome in ("detected", "same_workload", "false_alarm"):
            probabilities = [1.]
            for r in rows:
                eligible = not r["harmful"] if outcome == "false_alarm" else r["harmful"]
                if not eligible:
                    continue
                p = r["exact" if outcome == "same_workload" else "flag"]
                # An independent random ordering per PR, with no replacement.
                old = probabilities
                probabilities = [0.] * (len(old)+1)
                for k, v in enumerate(old):
                    probabilities[k] += v * (1-p)
                    probabilities[k+1] += v * p
            assert abs(sum(probabilities)-1.) < 1.e-12
            summary.extend(dict(budget=budget, outcome=outcome, count=k, probability=p)
                           for k, p in enumerate(probabilities) if p > 0.)
    save(root / "random_policy.csv", summary)


def classify(cases, data, threshold, harm):
    def row(case, i):
        return data[int(case["index"]), i]
    dev, *rest = cases
    assert int(dev["rows_rank"]) == 0
    speedup = 1 / row(dev, 0)["relative"]
    repeat = min(1 / row(dev, i)["relative"] for i in (1, 2))
    for case in rest:
        case["flag"] = row(case, 0)["relative"] > harm
        case["harmful"] = min(row(case, i)["lo"] for i in (1, 2)) > harm
        case["effect"] = min(row(case, i)["relative"] for i in (1, 2))
        case["cost"] = row(case, 0)["wall_s"]
    confirmed = [case for case in rest if case["harmful"]]
    worst = max(confirmed, key=lambda c: c["effect"], default={})
    pr = dict(entry=dev["entry"], development=dev["name"], speedup=speedup, repeat_min=repeat,
              admit=speedup >= threshold, repeat_admit=repeat >= threshold,
              harmful=bool(confirmed), count=len(confirmed), worst=worst.get("effect", 0),
              worst_workload=worst.get("name"), development_s=row(dev, 0)["wall_s"])
    return pr, rest


def rotate(root, tasks, data):
    """Relabel the development workload without changing the execution order."""
    rows = []
    for entry, matrix in tasks.items():
        base = "compile" if len(data[entry, "compile"]) == 18 else "direct"
        values = data[entry, base]
        if len(values) != 18:
            continue
        for dev in matrix:
            others = [dict(r) for r in matrix if r is not dev]
            ordered = [dict(dev, rows_rank="0"), *others]
            pr, _ = classify(ordered, values, 1.10, 1.20)
            rows.append(dict(**pr, index=dev["index"], baseline=base, scale_rank=int(dev["size_rank"]) or 6,
                             primary=dev["size_rank"] == "0", first_listed=dev["index"] == "0"))
    save(root / "development_points.csv", rows)


def simulation(cases, policy, budget):
    size = sorted(cases, key=lambda c: int(c["size_rank"]))
    rows = sorted(cases, key=lambda c: int(c["rows_rank"]))
    orders = {"none": [()], "minimum": [size], "next_largest": [size[::-1]],
              "few_rows": [rows], "random": permutations(cases), "all": [size]}
    costs, counts, flags, matches = [], [], [], []
    for order in orders[policy]:
        cost = 0
        visited = []
        for case in order:
            if policy != "all":
                if budget == "one" and visited:
                    break
                if budget != "one" and cost+case["cost"] > budget:
                    break
            cost += case["cost"]
            visited.append(case)
            if case["flag"] and policy != "all":
                break
        costs.append(cost)
        counts.append(len(visited))
        flags.append(any(c["flag"] for c in visited))
        matches.append(any(c["harmful"] and c["flag"] for c in visited))
    return tuple(statistics.mean(v) for v in (costs, counts, flags, matches))


def diagnostics(root):
    padding, graphs = [], []
    for run in (0, 1):
        path = root / f"diagnose{run}.jsonl.gz"
        if not path.exists():
            continue
        valid = {}
        for row in read(path):
            if row["kind"] == "pad":
                error = row["error"][-1] if row["error"] else ("", "")
                padding.append(dict(run=run, workload=row["workload"], rows=row["heads"],
                                    error_type=error[0], message=error[1], padded_pass=row["passed"],
                                    max_abs_error=row["max_abs_error"]))
            if row["kind"] == "check":
                valid[row["workload"], row["arm"]] = row["passed"]
            if row["kind"] == "time":
                data = row["samples"]
                for base in ("direct", "compile"):
                    good = valid[row["workload"], "target"] and valid.get((row["workload"], base), True)
                    med, lo, hi = ratio(data["target"], data[base])
                    graphs.append(dict(run=run, workload=row["workload"], prep=row["prep"],
                                       baseline=base, valid=good, relative=med, lo=lo, hi=hi,
                                       before_us=statistics.median(data[base]),
                                       after_us=statistics.median(data["target"])))
    if padding:
        save(root / "dot_check.csv", padding)
    if graphs:
        save(root / "layer_graphs.csv", graphs)


def tables(root):
    tasks, data = aggregate(root)
    sensitivity(root, tasks, data)
    rotate(root, tasks, data)
    decisions, summaries, alerts = [], [], []
    for mode in ("preferred", "direct"):
        for gate in (1.0, 1.1, 1.25):
            for harm in (1.1, 1.2, 1.3):
                subset = []
                group = dict(mode=mode, gate=gate, harm=harm)
                for entry, matrix in tasks.items():
                    base = "compile" if mode == "preferred" and len(data[entry, "compile"]) == 18 else "direct"
                    rows = data[entry, base]
                    if len(rows) != 18:
                        continue
                    pr, cases = classify([dict(r) for r in matrix], rows, gate, harm)
                    decisions.append(dict(**group, baseline=base, **pr))
                    if pr["admit"]:
                        subset.append((pr, cases))
                for budget in ("one", 1, 5, 30):
                    for name in ("none", "minimum", "next_largest", "random", "few_rows", "all"):
                        cost = cnt = tp = fp = exact = missed = 0
                        worst = 0
                        for pr, cases in subset:
                            c, n, flag, match = simulation(cases, name, budget)
                            cost += c
                            cnt += n
                            exact += match
                            tp += flag * pr["harmful"]
                            fp += flag * (not pr["harmful"])
                            missed += (1 - flag) * pr["harmful"]
                            if flag < 1:
                                worst = max(worst, pr["worst"])
                            if mode == "preferred" and gate == 1.1 and harm == 1.2:
                                alerts.append(dict(entry=pr["entry"], budget=budget, policy=name,
                                                   cost_s=c, tests=n, flag=flag, exact=match,
                                                   harmful=pr["harmful"]))
                        summaries.append(dict(**group, budget=budget, policy=name, admitted=len(subset),
                                              repeat=sum(pr["repeat_admit"] for pr, _ in subset),
                                              harmful=sum(pr["harmful"] for pr, _ in subset),
                                              detected=tp, missed=missed, same_workload=exact,
                                              false_alarm=fp, worst_possible_miss=worst, tests=cnt,
                                              extra_s=cost, development_s=sum(pr["development_s"]
                                                                             for pr, _ in subset)))
    save(root / "decisions.csv", decisions)
    save(root / "policy.csv", summaries)
    save(root / "alerts.csv", alerts)
    random_distribution(root, alerts)
    diagnostics(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    tables(parser.parse_args().out)
