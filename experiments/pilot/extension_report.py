"""Preserve primary baselines and distinguish new cases from new PRs."""
import csv
from collections import defaultdict
from statistics import median

from .report import HERE, RESULTS, ratio, read, save


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def get_entry(root, cases):
    entry = cases[0]["entry"]
    group = cases[0]["group"]
    data = {}
    for run in range(3):
        file = root / "extension" / f"add-{entry.split('/')[1]}-{run}.jsonl.gz"
        raw = read(file)
        assert raw[1]["entry"] == entry and raw[1]["run"] == run and raw[1]["group"] == group
        by_id = defaultdict(dict)
        for item in raw:
            if "index" in item:
                by_id[item["index"]][item["kind"]] = item
        assert next(iter(by_id)) == int(cases[0]["index"])
        for c in cases:
            idx = int(c["index"])
            values = by_id[idx]
            assert values["cost"]["workload"] == c["name"]
            row = dict(entry=entry, group=group, workload=c["name"], index=idx, run=run,
                       development=c["development"] == "True", elapsed_s=values["cost"]["elapsed_s"],
                       recorded="time" in values, reason=values.get("failed", {}).get("error"))
            data[idx, run] = row
            if not row["recorded"]:
                continue
            trial = values["time"]
            valid, samples = trial["valid"], trial["samples"]
            row.update(target_valid=valid["target"], compiled_valid=valid.get("compile"),
                       compile_error=values.get("unavailable", {}).get("error"),
                       after_us=median(samples["target"]))
            for base in ("direct", "compile"):
                if base in samples:
                    point, lo, hi = ratio(samples["target"], samples[base])
                    row[base+"_us"] = median(samples[base])
                    row[base+"_valid"] = valid["target"] and (base == "direct" or valid[base])
                    row[base+"_relative"], row[base+"_lo"], row[base+"_hi"] = point, lo, hi
    return data


def decision(cases, data, prior, mode):
    group, entry = cases[0]["group"], cases[0]["entry"]
    direct = all(v.get("direct_valid") for v in data.values())
    if group == "omitted":
        assert prior["development"] == cases[0]["name"]
        base = prior["dev_baseline"]
        admit = prior["admit"] == "True"
        prior_harm = prior["harmful"] == "True"
    else:
        compiled = all(v.get("compile_valid") for v in data.values())
        base = "compile" if mode == "preferred" and compiled else "direct"
        admit = prior_harm = None
    details = []
    for c in cases:
        r = [data[int(c["index"]), i] for i in range(3)]
        valid = all(v.get(base+"_valid") for v in r)
        values = dict(group=group, entry=entry, mode=mode, baseline=base, workload=c["name"],
                      development=c["development"] == "True", valid=valid, cost_s=r[0]["elapsed_s"])
        if valid:
            values.update(screen=r[0][base+"_relative"],
                          confirm1=r[1][base+"_relative"], confirm2=r[2][base+"_relative"],
                          min_lo=min(v[base+"_lo"] for v in r[1:]),
                          effect=min(v[base+"_relative"] for v in r[1:]))
            if not values["development"]:
                values.update(flag=values["screen"] > 1.20, confirmed=values["min_lo"] > 1.20)
        details.append(values)
    dev, *rest = details
    eligible = group == "omitted" or direct
    renewal = repeat = None
    if dev["valid"]:
        renewal = 1/dev["screen"]
        repeat = 1/max(dev["confirm1"], dev["confirm2"]) >= 1.10
    if group == "short" and eligible:
        admit = renewal >= 1.10
    confirmed = [r for r in rest if r.get("confirmed")]
    alerts = [r for r in rest if r.get("flag")]
    worst = max(confirmed, key=lambda r: r["effect"], default={})
    out = dict(group=group, entry=entry, mode=mode, baseline=base, development=dev["workload"],
               dev_speedup=renewal, repeat_admit=repeat, eligible=eligible, admit=admit,
               prior_harm=prior_harm, extra=len(rest), covered=sum(bool(r["valid"]) for r in rest),
               confirmed=len(confirmed), alarms=len(alerts),
               localized=sum(bool(r.get("flag")) for r in confirmed), worst=worst.get("effect"),
               workload=worst.get("workload"), new_pr=bool(admit and confirmed and not prior_harm))
    return out, details


def tables(root):
    old = {(row["entry"], row["mode"]): row for row in records(root / "baseline_checks.csv")}
    matrix, costs, prs, cases = defaultdict(list), [], [], []
    for r in records(HERE / "extension.csv"):
        matrix[r["entry"]].append(r)
    for entry, rows in matrix.items():
        data = get_entry(root, rows)
        costs.extend(data.values())
        for mode in ("preferred", "direct"):
            item, details = decision(rows, data, old.get((entry, mode)), mode)
            cases.extend(details)
            prs.append(item)
    save(root / "extension_costs.csv", costs)
    save(root / "extension_tests.csv", cases)
    save(root / "extension_prs.csv", prs)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    tables(p.parse_args().out)
