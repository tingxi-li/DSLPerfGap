"""Descriptive stress tests for the admission and detection results."""
import argparse
from collections import defaultdict
from math import comb, prod
from pathlib import Path
import statistics as st

import numpy as np

from .analyze import DEV, THRESH, DEFAULT, analyze, subsets
from .build import HERE, RESULTS
from .design import read
from .policies import COUNTS, FIXED, POLICIES, evaluate
from .stats import bound, data, lower_rank, write_csv


def planned():
    total = 0
    for f in ("workloads", "history_inputs", "lineage_inputs", "dispatch_inputs"):
        total += sum(int(x["minimum"]) != 0 for x in read(HERE/(f+".csv")))
    return 2*total


def key(x):
    return x["study"], x["id"]


def extended(p, cases, scope, root=RESULTS):
    """Additional simultaneous bound and timing-order diagnostics."""
    lows = defaultdict(list)
    for r in (1, 2):
        log = data(root/p["study"]/f"{p['id']}-{r}.jsonl.gz")
        for row in log:
            if row["kind"] != "time" or row["index"] == p["dev_index"]:
                continue
            samples = row["samples"]
            a = np.asarray(samples["new"])/samples["old"]
            lows[row["index"]].append(bound(a, scope))
    for c in cases:
        if c["dev"]:
            continue
        a, b = lows[c["index"]]
        assert a <= c["family_lo1"] and b <= c["family_lo2"]
        order = min(c[k+str(r)] for k in ("old_first", "new_first") for r in (1, 2))
        yield dict(study=p["study"], id=p["id"], series=p["series"], project=p["project"],
                   pr=p["pr"], index=c["index"], name=c["name"], primary=p["primary"],
                   harmful=c["harmed"], bound1=a, bound2=b, adjusted=int(min(a, b)>THRESH),
                   order_lower=order, both_order=int(c["harmed"] and order>THRESH),
                   pair_exact=c["exact"], exact_harm=int(c["harmed"] and c["exact"]),
                   delta_lower=c["delta_lower"],
                   **{f"plus{v}":int(c["harmed"] and c["delta_lower"]>v) for v in (0,2,5,10,20)})


def scenarios(p, cells):
    valid = [c for c in cells if c["valid"]]
    assert len(valid) == len(cells)
    labels = sum(c["harmed"] for c in valid)
    for c in valid:
        accepted = c["admitted"]
        assert accepted == int(c["ratio0"] <= 1/DEV)
        harmful = int(labels > c["harmed"])
        yield dict(study=p["study"], id=p["id"], series=p["series"], project=p["project"],
                   pr=p["pr"], index=c["index"], name=c["name"], size=c["size"], original=c["dev"],
                   documented=c["documented"], admit=accepted, strict=c["certified_gain"],
                   harmful=harmful, accepts_harmful=accepted*harmful, ratio0=c["ratio0"],
                   held_count=len(valid)-1)


def choice(by_pr, group, name):
    for mode in ("original", "minimum", "maximum", "uniform", "documented"):
        grants, misses, possible = [], [], []
        for p in group:
            opts = by_pr[key(p)]
            if mode == "original":
                opts = [x for x in opts if x["original"]]
            elif mode == "documented":
                opts = [x for x in opts if x["documented"]]
            elif mode in ("minimum", "maximum"):
                sign = -1 if mode == "maximum" else 1
                opts = [min(opts, key=lambda x: (sign*x["size"], x["index"]))]
            if not opts:
                continue
            grants.append(st.mean(x["admit"] for x in opts))
            misses.append(st.mean(x["accepts_harmful"] for x in opts))
            possible.append(int(any(x["accepts_harmful"] for x in opts)))
        if grants:
            yield dict(subset=name, rule=mode, evaluated=len(grants),
                       admitted=sum(grants), admitted_with_loss=sum(misses),
                       possible=sum(possible), min_admit=min(grants), max_admit=max(grants))


def probabilities(p):
    # Independent random permutations for different PRs of the same fixed inputs.
    mass = np.ones(1)
    for x in p:
        assert 0 <= x <= 1
        mass = np.convolve(mass, [1-x, x])
    assert np.isclose(mass.sum(),1)
    return mass


def has_label(inputs, policy, k):
    held = [x for x in inputs if not x["dev"]]
    total, pos = len(held), sum(c["harmed"] for c in held)
    if policy == "uniform":
        k = min(total,k)
        return 1 - comb(total-pos, k)/comb(total, k)
    return int(any(c["harmed"] and c[policy] <= k for c in held))


def budgets(name, passed, inputs, policy_results):
    positive = [p for p in passed if p["harm"]]
    if not passed:
        return
    for k in COUNTS:
        scores = {method:[policy_results[key(p), method, k] for p in passed] for method in POLICIES}
        mass = {field:probabilities([x[field] for x in scores["uniform"] if x["harm"]])
                for field in ("hit","located")}
        for method in POLICIES:
            items = scores[method]
            money = [i["seconds"] for i in items]
            flags = sum(i["hit"] for i in items)
            located = sum(i["located"] for i in items)
            coverage = sum(has_label(inputs[key(p)],method,k) for p in positive)
            assert coverage + 1e-9 >= located
            row = dict(subset=name, k=k, policy=method, admitted=len(passed), positives=len(positive),
                       coverage=coverage, hit=flags, located=located, false=sum(i["false"] for i in items),
                       seconds=sum(money), median_pr_s=st.median(money), max_s=max(money),
                       max_share=max(money)/sum(money), max_pr=passed[money.index(max(money))]["url"],
                       full_s=sum(p["full_seconds"] for p in passed),
                       expected_full_median_s=st.median(p["full_seconds"] for p in passed))
            for metric, value in (("hit",flags),("located",located)):
                m = mass[metric]
                row[metric+"_uniform_mean"] = float(np.arange(len(m))@m)
                row[metric+"_uniform_none"] = float(m[0])
                row[metric+"_uniform_all"] = float(m[-1])
                if method != "uniform":
                    row[metric+"_uniform_ge"] = float(m[int(value):].sum())
            if method != "uniform":
                for comparator in FIXED:
                    overlap = 0
                    same_set = 0
                    for p in passed:
                        tests = [x for x in inputs[key(p)] if not x["dev"]]
                        a,b = [[q["index"] for q in sorted(tests, key=lambda x:x[k1])[:k]]
                               for k1 in (method,comparator)]
                        overlap += a == b
                        same_set += set(a) == set(b)
                    row["identical_"+comparator] = overlap
                    row["same_set_"+comparator] = same_set
            yield row


def multiplicity(group, name, stresses):
    output = {}
    for field in ("harmful", "adjusted", "both_order","exact_harm","plus0","plus2","plus5","plus10","plus20"):
        output[field] = sum(any(x[field] for x in stresses[key(p)]) for p in group)
    assert output["harmful"] == sum(p["harm"] for p in group)
    assert output["plus2"] == sum(p["harm2"] for p in group)
    return dict(subset=name, n=len(group), all_pairs_exact=sum(p["n_exact"] == p["n"] for p in group),
                all_exact_harm=sum(p["harm"] for p in group if p["n_exact"] == p["n"]), **output)


def clusters(name, group):
    for tag in ("repository","family"):
        names = {k["url"].split("/pull/")[0] if tag == "repository" else k["family"] for k in group}
        for hit in sorted(names):
            members = [p for p in group if (p["url"].split("/pull/")[0] if tag == "repository"
                                              else p["family"]) == hit]
            other = [p for p in group if p not in members]
            def f(q):
                return (len(q), sum(p["primary"] for p in q), sum(p["primary"]*p["harm"] for p in q))
            n,a,h = f(members)
            m,b,g = f(other)
            yield dict(subset=name, by=tag, cluster=hit, complete=n, admitted=a, harms=h,
                       excluded_n=m, excluded_admitted=b, excluded_harms=g)


def multiple(p, cells):
    gate = [c for c in cells if c["documented"]]
    held = [c for c in cells if not c["documented"]]
    assert gate
    row = dict(study=p["study"], id=p["id"], project=p["project"], pr=p["pr"],
               n_gate=len(gate), n_other=len(held), any_other=int(bool(held)), url=p["url"],
               in_gate=sum(c["harmed"] for c in gate),
               held_pos=sum(c["harmed"] for c in held) if held else None)
    for r in range(3):
        ts = [c["ratio"+str(r)] for c in gate]
        gain = 1/st.geometric_mean(ts)
        row.update({f"gain{r}":gain,f"worst{r}":max(ts),f"gate{r}":int(gain>=DEV and max(ts)<=THRESH)})
    row.update(stable=int(all(row[f"gate{r}"] for r in range(3))))
    return row


def report(t, decisions, dest=DEFAULT):
    cells, stress, dev = defaultdict(list), {}, {}
    scope = planned()
    print("Family of input-process bounds",scope,"order",lower_rank(31,scope))
    for c in t["pairs"]:
        cells[key(c)].append(c)
    select = [p for p in t["prs"] if p["complete"]]
    for p in select:
        idx = key(p)
        stress[idx] = list(extended(p, cells[idx], scope))
        dev[idx] = list(scenarios(p, cells[idx]))
        original, = (y for y in dev[idx] if y["original"])
        assert original["accepts_harmful"] == p["primary"]*p["harm"]
    budget_data = {(key(x),x["policy"],int(x["budget"])):x for x in decisions if x["unit"]=="queries"}
    many = [multiple(p, cells[key(p)]) for p in select
            if (p["series"] == "new" and p["source"] == "table") or
               (p["series"] == "dispatch" and p["source"] == "dimensions")]
    collected = dict(reassign_cases=sum(dev.values(),[]), floor_inputs=sum(stress.values(),[]),
                     repeated_gates=many, choice=[], concentration=[], robust=[], budget_bounds=[])
    for name, group in subsets(select):
        passed = [x for x in group if x["primary"]]
        collected["robust"].append(multiplicity(passed,name,stress))
        collected["choice"].extend(choice(dev,group,name))
        collected["concentration"].extend(clusters(name,group))
        collected["budget_bounds"].extend(budgets(name,passed,cells,budget_data))
    for k, table in collected.items():
        write_csv(dest/(k+".csv"), table)
    return collected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", nargs="+", default=["cohort","history","dispatch","lineage"])
    p.add_argument("--dest", type=Path, default=DEFAULT)
    a = p.parse_args()
    t = analyze(a.study,a.dest)
    decisions, _ = evaluate(t["prs"],t["pairs"],a.dest)
    print(*report(t,decisions,a.dest)["robust"],sep="\n")
