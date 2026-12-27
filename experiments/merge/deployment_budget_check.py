"""Directly enumerate the unordered pairs for k=2 without the tie-group estimator."""
from collections import defaultdict
from itertools import combinations
from math import isclose

from .design import read
from .graph_report import ROOT


def rank(rows,policy):
    a,b=sorted(int(t["volume"]) for t in rows)
    if policy=="uniform":
        return (0,)
    if policy=="minimum":
        return a,b
    if policy=="maximum":
        return -b,-a
    if policy=="extremes":
        return a,-b
    assert policy in ("frequency","exposure")
    def score(t):
        return int(t["sites"])*(1 if policy=="frequency" else int(t["volume"]))
    return tuple(sorted(-score(z) for z in rows))


def verify(dest=ROOT):
    base=read(dest/"deployment_budget_inputs.csv")
    signals={(q["key"],q["rule"]):q for q in read(dest/"deployment_warning_settings.csv")}
    groups=defaultdict(list)
    for t in base:
        if int(t["sites"]):
            groups[t["panel"],t["pr"]].append(t)
    checked=0
    choices={}
    for v in read(dest/"deployment_budget_prs.csv"):
        if v["budget"]!="2":
            continue
        pair=(v["panel"],v["pr"])
        name=pair+(v["policy"],)
        if name not in choices:
            pairs=list(combinations(groups[pair],2))
            ranks=[rank(q,v["policy"]) for q in pairs]
            best=min(ranks)
            choices[name]=[tuple(t["key"] for t in q)
                           for q,s in zip(pairs,ranks,strict=True) if s==best]
        possibilities=choices[name]
        sums=defaultdict(int)
        for items in possibilities:
            a,b=(signals[key,v["rule"]] for key in items)
            slow1,slow2=(q["label"]=="slower" for q in (a,b))
            flag1,flag2=(int(q[v["method"]]) for q in (a,b))
            sums["located"] += (flag1 and slow1) or (flag2 and slow2)
            sums["covered"] += slow1 or slow2
            sums["warn"] += flag1+flag2
            sums["warn_slower"] += flag1*slow1+flag2*slow2
        for key,x in sums.items():
            assert isclose(x/len(possibilities),float(v[key]),rel_tol=1e-14), (name,v,key,x)
            checked+=1
    assert len(groups)==20 and len(choices)==120 and checked==4800
    print("All two-setting selections",len(choices),"direct expectation checks",checked)


if __name__=="__main__":
    verify()
