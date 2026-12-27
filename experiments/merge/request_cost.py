"""Separate the prefill cost from the subsequent average step at fixed budgets."""
from collections import defaultdict
from statistics import mean, median

from .build import RESULTS
from .design import read
from .graph_report import ROOT, by
from .request_report import MODELS
from .stats import data,write_csv

TARGET=32
HORIZONS=(1,2,4,8,16)
RULES=[("zero",0),("prompt",0)]+[(rule,h) for h in HORIZONS
       for rule in ("prefix","step","separate")]+[("whole",TARGET)]
KEYS=("model","prompt","mode")


def estimate(rule,h,p,t):
    if rule=="zero":
        return 1.
    assert (rule,h) in RULES and t>=p>0
    if rule in ("prompt","prefix","whole"):
        return t
    assert t>p and h>0
    if rule=="step":
        return t-p
    assert rule=="separate"
    return p+TARGET*(t-p)/h


def label(lo,hi):
    assert 0 < lo <= hi
    if lo>1.01:
        return "loss"
    if hi<.99:
        return "gain"
    if lo>.99 and hi<1.01:
        return "bounded"
    return "unresolved"


def ready(arm,times,h):
    return times["through"+str(h)][arm]


def screen(group,h,rule):
    # No sample after h enters a prediction or its duplicate-parent check.
    estimates = defaultdict(list)
    elapsed=0.
    for request in range(6):
        times=group[request]
        block={}
        for arm in ("old","new","aa"):
            p=ready(arm,times,0)
            x=ready(arm,times,h)
            assert len(x)==len(p)==7
            if rule!="zero":
                elapsed+=sum(x)
            block[arm]=[estimate(rule,h,a,b) for a,b in zip(p,x)]
        for arm in ("new","aa"):
            estimates[arm].append(median(v/u for u,v in zip(block["old"],block[arm])))
    return median(estimates["new"]),median(estimates["aa"]),elapsed


def record(row,times,valid):
    target=float(row["through32_ratio"])
    truth=label(float(row["through32_lower"]),float(row["through32_upper"]))
    if row["through32_material"]:
        assert int(row["through32_material"])=={"loss":1,"gain":-1}.get(truth,0)
    include=int(valid and bool(row["through32_material"]))
    out={k:row[k] for k in KEYS}
    divisor=screen(times,TARGET,"whole")[2]
    for rule,h in RULES:
        observed,aa,cost=screen(times,h,rule)
        pred=label(observed,observed)
        confirmed=truth in ("loss","gain")
        yield dict(**out,h=h,method=rule,valid=int(valid),include=include,
                   truth=truth if include else "excluded",target=target,
                   estimate=observed,aa=aa,screen_stable=int(.99<aa<1.01),
                   prediction=pred,error=100*abs(observed-target),signed=100*(observed-target),
                   cost_us=cost,whole_us=divisor,fraction=cost/divisor,
                   warning=int(pred=="loss"),confirmed=int(confirmed),recovered=int(confirmed and pred==truth),
                   hit=int(truth==pred=="loss"),gain=int(truth==pred=="gain"),
                   wrong=int(confirmed and pred in ("loss","gain") and pred!=truth),
                   false=int(pred=="loss" and truth in ("bounded","gain")),
                   unclear=int(pred=="loss" and truth=="unresolved"))


def summarize(inputs):
    for keys,g in sorted(by(inputs,("mode","method","h")).items()):
        assert len(g)==(4 if keys[0]=="eager" else 8)
        base=[x for x in g if x["include"]]
        for check in (0,1):
            use=[x for x in base if not check or x["screen_stable"]]
            denom=sum(t["whole_us"] for t in g)
            yield dict(mode=keys[0],method=keys[1],h=keys[2],filter_aa=check,
                       attempted=len(g),eligible=len(base),covered=len(use),
                       losses=sum(t["truth"]=="loss" for t in use),
                       gains=sum(t["truth"]=="gain" for t in use),
                       bounded=sum(t["truth"]=="bounded" for t in use),
                       unresolved=sum(t["truth"]=="unresolved" for t in use),
                       mae=mean(t["error"] for t in use) if use else None,
                       largest=max((t["error"] for t in use),default=None),
                       fraction=sum(t["cost_us"] for t in g)/denom,
                       seconds=sum(t["cost_us"] for t in g)/1e6,
                       **{k:sum(t[k] for t in use) for k in
                          ("confirmed","recovered","hit","gain","wrong","warning","false","unclear")})


def report(root=RESULTS,dest=ROOT):
    summary=read(dest/"request_summary.csv")
    scores=by(read(dest/"request_checks.csv"),KEYS)
    curves=by(read(dest/"request_curves.csv"),KEYS)
    observations={}
    for model in MODELS:
        x=data(root/"request"/f"{model}-0.jsonl.gz")
        for r in x:
            if r["kind"]!="time" or not r["phase"].startswith("through"):
                continue
            q=(model,str(r["prompt"]),r["mode"])
            ts=observations.setdefault(q,{}).setdefault(r["request"],{})
            assert r["phase"] not in ts
            ts[r["phase"]]=r["samples"]
    assert len(observations)==len(summary)==20
    predictions=[]
    for row in summary:
        q=tuple(row[k] for k in KEYS)
        assert len(scores[q])==54
        ok=all(int(v["valid"]) for v in scores[q])
        target,=[c for c in curves[q] if c["phase"]=="through32" and c["arm"]=="new"]
        cases=list(record(row,observations[q],ok))
        assert abs(cases[-1]["estimate"]-float(target["ratio0"]))<1e-10
        predictions.extend(cases)
    totals=list(summarize(predictions))
    assert len(totals)==6*len(RULES) and len(predictions)==20*len(RULES)
    write_csv(dest/"request_predictions.csv",predictions)
    write_csv(dest/"request_cost.csv",totals)
    return totals


if __name__=="__main__":
    for row in report():
        if row["mode"]=="matched" and row["h"]==1 and not row["filter_aa"]:
            print(row["method"],row["covered"],row["mae"],row["recovered"])
