"""Break-even mixture and detection severity with separate confirmation runs."""
import argparse
from collections import defaultdict
import math
import statistics as st

from .analyze import DEFAULT, RESULTS, read, subsets
from .policies import POLICIES
from .stats import data, lower_rank, write_csv


def crossing(dev, held):
    """Fraction of held calls that cancels savings, if signs are established."""
    if not (dev < 0 < held):
        return None
    return -dev/(held-dev)


def two_cases(x, y):
    d, h = x["delta"], y["delta"]
    p = crossing(d, h)
    lower = crossing(x["hi"], y["hi"])
    upper = crossing(x["lo"], y["lo"])
    if None in (lower, upper):
        lower, upper = None, None
    else:
        assert 0 < lower <= p <= upper < 1
    share = crossing(d/x["old"], h/y["old"])
    return dict(dev_delta=d, bad_delta=h, dev_old=x["old"], bad_old=y["old"],
                p=p, mean_p=crossing(x["mean"], y["mean"]), time_share=share,
                lower=lower, upper=upper, equal_delta=(d+h)/2, equal_pct=100*(d+h)/(x["old"]+y["old"]))


def process(root, pr, rows, i, n):
    path = root/pr["study"]/(pr["id"]+f"-{i}.jsonl.gz")
    raw = {str(x["index"]): x for x in data(path) if x["kind"] == "time"}
    assert set(raw) == {r["index"] for r in rows}
    details = {}
    for r in rows:
        cell = raw[r["index"]]
        assert cell["valid"] and cell["workload"] == r["name"]
        samples = cell["samples"]
        a, b = samples["old"], samples["new"]
        diff = sorted(y-x for x, y in zip(a, b, strict=True))
        assert len(diff) == 31
        delta = st.median(diff)
        old = st.median(a)
        assert delta == float(r["delta"+str(i)]) and old == float(r["old_us"+str(i)])
        k = lower_rank(len(diff), 4*n)
        assert k
        details[r["index"]] = dict(delta=delta, old=old, mean=st.mean(diff), lo=diff[k-1], hi=diff[-k])
    return details


def key(x):
    return x["study"], x["id"]


def contrasts(pr, rows, test):
    meta = {k: pr[k] for k in ("study", "series", "project", "pr", "id", "url", "scope", "source",
                               "dev_index", "dev")}
    cases = []
    dev = pr["dev_index"]
    for r in rows:
        if r["dev"] == "1" or r["harmed"] != "1":
            continue
        idx = r["index"]
        item = dict(**meta, index=idx, name=r["name"], ratio_min=float(r["smaller_ratio"]),
                    delta_min=float(r["smaller_delta"]), documented=int(r["documented"]))
        for i, obs in test.items():
            item.update({k+str(i): v for k, v in two_cases(obs[dev], obs[idx]).items()})
        item["equal_loss"] = int(min(item["equal_delta1"], item["equal_delta2"]) > 0)
        cases.append(item)
    assert len(cases) == int(pr["n_harm_held"])
    worst = max(cases, key=lambda c: (c["delta_min"], -int(c["index"])), default=None)
    summary = dict(**meta, n=len(rows), harms=len(cases),
                   max_delta=worst["delta_min"] if worst else 0.,
                   max_ratio=max((x["ratio_min"] for x in cases), default=None),
                   arg_delta=worst["index"] if worst else None,
                   equal_loss=int(any(x["equal_loss"] for x in cases)))
    for i, obs in test.items():
        for subset in ("all", "held"):
            group = [y for j, y in obs.items() if subset == "all" or j != dev]
            baseline = sum(x["old"] for x in group)
            summary[subset+"_pct"+str(i)] = 100*sum(x["delta"] for x in group)/baseline
            summary[subset+"_mean_us"+str(i)] = st.mean(x["mean"] for x in group)
    return cases, summary


def expected_max(chances):
    """The maximum is x if this PR is missed and all larger ones are found."""
    left, total = 1., 0.
    for x, miss in sorted(chances, reverse=True):
        assert x >= 0 and -1e-12 <= miss <= 1+1e-12
        total += left*x*miss
        left *= 1-miss
    return total


def residual(prs, aggregate, policies):
    for subset, members in subsets(prs):
        selected = [aggregate[key(x)] for x in members if int(x["harm"])]
        if not selected:
            continue
        for k in (1, 2, 3, 5):
            for policy in POLICIES:
                for count in ("hit", "located"):
                    miss = [1-float(policies[key(x),k,policy][count]) for x in selected]
                    worst_us = expected_max([(x["max_delta"], prob) for x, prob in zip(selected, miss)])
                    worst_relative = expected_max([(x["max_ratio"]-1, prob) for x, prob in zip(selected, miss)])
                    yield dict(subset=subset, k=k, policy=policy, require=count, admitted=len(members),
                               positives=len(selected), miss=sum(miss),
                               p_miss_any=1-math.prod(1-p for p in miss),
                               expected_worst_us=worst_us, expected_worst_pct=100*worst_relative,
                               equal_harms=sum(x["equal_loss"] for x in selected),
                               equal_miss=sum(x["equal_loss"]*p for x, p in zip(selected, miss)))


def main(root=RESULTS, dest=DEFAULT):
    prs = [r for r in read(dest/"prs.csv") if r["primary"] == "1"]
    all_rows = read(dest/"pairs.csv")
    groups = defaultdict(list)
    for x in all_rows:
        groups[key(x)].append(x)
    controls = {(key(x), int(x["budget"]), x["policy"]): x for x in read(dest/"policy_prs.csv")
                if x["unit"] == "queries"}
    cases, summaries = [], {}
    for pr in prs:
        rows = groups[key(pr)]
        test = {i: process(root, pr, rows, i, len(all_rows)) for i in (1, 2)}
        pairs, points = contrasts(pr, rows, test)
        cases.extend(pairs)
        summaries[key(pr)] = points
    policies = list(residual(prs, summaries, controls))
    print(len(prs), "admitted,", len(cases), "cases, rank", lower_rank(31, 4*len(all_rows)))
    write_csv(dest/"exposure_prs.csv", list(summaries.values()))
    if cases:
        write_csv(dest/"exposure.csv", cases)
        write_csv(dest/"residual.csv", policies)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replica", action="store_true")
    args = p.parse_args()
    main(dest=DEFAULT/"replication" if args.replica else DEFAULT)
