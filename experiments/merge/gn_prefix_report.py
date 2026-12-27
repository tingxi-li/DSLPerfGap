"""Paired prefix, disjoint allocation and specialization tests on the same model."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, median

from .build import RESULTS
from .gn_prefix_check import parse
from .gn_prefix_plan import BLOCKS, FIELDS, MODELS, N, ORIGINS, SPECIAL, caption, sites
from .gn_prefix_pools import count
from .graph_report import ROOT, by
from .stats import lower_rank, write_csv

BASES = ("old","aa")
CELL = (*FIELDS,"phase","source","effect")
COUNT = len(sites())*len(BLOCKS)*len(ORIGINS)*2                  # 64 first/all claims
CURVE = sum(map(len,sites().values()))                          # All Git prefixes


def order(values, family=1):
    rank = lower_rank(len(values),2*family)
    assert rank > 0
    seq = sorted(values)
    return rank, seq[rank-1], seq[-rank]


def direction(lo, hi, valid=True, stable=True, margin=1.):
    assert lo <= hi
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    if lo > margin:
        return "loss"
    if hi < -margin:
        return "gain"
    if lo >= -margin and hi <= margin:
        return "bounded"
    return "unresolved"


def paired(t, src, base):
    """All arithmetic is within randomized blocks, including the interaction."""
    p = t.get("panel",0)
    if p and src!="git":
        return
    s, ok = t["samples"], t["valid"]
    prefix = src+"_"
    v = {a.removeprefix(prefix):x for a,x in s.items() if a.startswith(prefix)}
    g = {a.removeprefix(prefix):x for a,x in ok.items() if a.startswith(prefix)}
    old = v[base]
    drift = [100*(b-a)/a for a,b in zip(v["old"],v["aa"],strict=True)]
    def estimate(key, values, denom, valid, extra=0):
        pct = [100*x/y for x,y in zip(values,denom,strict=True)]
        return dict(**{f:t[f] for f in (*FIELDS,"run","request","phase")}, source=src, base=base,panel=p,
                    effect=key, pct=median(pct), delta_us=median(values), base_us=median(denom),
                    old_us=median(old), aa_pct=median(drift), other_aa=extra, valid=int(valid))
    def combo(key, pos, neg, denom=base):
        valid = all(g[q] for q in (*BASES,*pos,*neg,denom))
        values = [sum(v[q][i] for q in pos)-sum(v[q][i] for q in neg) for i in range(len(old))]
        return estimate(key, values, v[denom], valid)
    if p:
        assert t["phase"]=="graph" and src=="git" and p in (1,2)
        yield combo("repeat_panel"+str(p), ["aa"], ["old"], "old")
        for name in sorted(set(v)-set(BASES)):
            assert name.startswith("p")
            yield combo(name,[name],[base])
        return
    yield combo("repeat", ["aa"], ["old"], "old")
    for name in sorted(set(v)-set(BASES)):
        yield combo(name, [name], [base])
    yield combo("interaction", ["all",base], ["first","rest"])
    yield combo("first_given_rest", ["all"], ["rest"])
    yield combo("rest_given_first", ["all"], ["first"])
    if src=="git" and t["phase"]=="graph":
        for name in SPECIAL[:2]:
            yield combo(name+"_vs_first", [name], ["first"], "first")
    if src=="git":
        other = [100*(y-x)/x for x,y in zip(s["release_old"],s["release_aa"],strict=True)]
        for name in ("first","rest","all"):
            valid = all(ok[label+"_"+q] for label in ORIGINS for q in (*BASES,name))
            # Measure percentage-point difference. Keep absolute residuals separately in microseconds.
            groups = zip(old,v[name],s["release_"+base],s["release_"+name],strict=True)
            parts = [(100*((y-x)/x-(b-a)/a),(y-x)-(b-a)) for x,y,a,b in groups]
            effect = estimate("git_minus_release_"+name, [x[1] for x in parts], old,valid,median(other))
            effect["pct"] = median(x[0] for x in parts)
            yield effect


def within(items):
    assert len(items)==N and {v["request"] for v in items}==set(range(N))
    rank, lo, hi = order([x["pct"] for x in items])
    metrics = {k:median(v[k] for v in items) for k in ("pct","base_us","old_us","delta_us","aa_pct","other_aa")}
    return dict(valid=int(all(t["valid"] for t in items)), rank=rank, lo=lo, hi=hi,
                stable=int(max(abs(metrics["aa_pct"]),abs(metrics["other_aa"]))<1.), **metrics)


def pooled(g, family):
    assert len(g)==4*N
    data = by(g,("base",))
    assert len(data)==2 and all(len(y)==2*N for y in data.values())
    bounds = [order([x["pct"] for x in z], family*2) for z in data.values()]
    return bounds[0][0], min(t[1] for t in bounds), max(t[2] for t in bounds)


def verdict(z, rows):
    assert len(z)==6
    t = {(x["run"],x["base"]):x for x in z}
    assert set(t)==set(product(range(3), BASES))
    effect = z[0]["effect"]
    held = [x for x in z if x["run"]]
    lo, hi = min(x["lo"] for x in held), max(x["hi"] for x in held)
    valid, stable = min(x["valid"] for x in z), min(x["stable"] for x in held)
    result = dict(valid=valid,stable=stable,lo=lo,hi=hi,classification=direction(lo,hi,valid,stable),
                  at2=direction(lo,hi,valid,stable,2),
                  screen=t[0,"old"]["pct"],process1=t[1,"old"]["pct"],process2=t[2,"old"]["pct"],
                  max_drift=max(max(abs(x["aa_pct"]),abs(x["other_aa"])) for x in held),
                  **{col:mean(t[j,"old"][col] for j in (1,2)) for col in ("pct","delta_us","base_us")})
    extra = [("joint",COUNT)] if effect in ("first","all") else []
    if z[0]["phase"]=="graph" and z[0]["source"]=="git":
        n = len(sites()[tuple(z[0][k] for k in FIELDS)])
        where = {caption(i,n):i for i in range(1,n+1)}
        if effect in where:
            result["prefix"] = where[effect]
            extra.append(("curve",CURVE))
    for tag, family in extra:
        rank, a, b = pooled([v for v in rows if v["run"]],family)
        result.update({tag+"_rank":rank,tag+"_lo":a,tag+"_hi":b,tag:direction(a,b,valid,stable)})
    return result


def summarize(values):
    groups = by(values,CELL)
    fields = (*CELL,"base","run")
    runs = [dict(zip(fields,k),**within(v)) for k,v in sorted(by(values,fields).items())]
    estimates = [dict(zip(CELL,k),**verdict(v,groups[k])) for k,v in sorted(by(runs,CELL).items())]
    assert len(estimates)==len(groups)
    assert sum("joint" in x for x in estimates)==COUNT
    assert sum("curve" in x for x in estimates)==CURVE
    return runs, estimates


def shape(classes):
    """First evidence of benefit, first permanent benefit, and reversals after gains."""
    n = len(classes)
    first = next((i for i,x in enumerate(classes,1) if x=="gain"),None)
    stays = next((i for i in range(1,n+1) if all(x=="gain" for x in classes[i-1:])),None)
    return dict(first_gain=first, permanent=stays, gains=classes.count("gain"),losses=classes.count("loss"),
                loss_after_gain=int(first is not None and "loss" in classes[first:]),
                opposite=int((classes[0],classes[-1]) in (("loss","gain"),("gain","loss"))),
                first=classes[0], all=classes[-1])


def forecast(calls, k, old):
    assert k>0 and k<=len(calls) and old>0
    return (100*sum(x["delta0"] for x in calls[:k])/old,
            100*k*calls[0]["delta0"]/old)


def paths(estimates, runs):
    curves = [v for v in estimates if "prefix" in v]
    baseline = {tuple(v[k] for k in FIELDS):v["old_us"] for v in runs
                if v["phase"]=="graph" and v["source"]=="git" and v["effect"]=="first"
                and v["base"]=="old" and not v["run"]}
    contrast, totals = [], []
    for key,group in sorted(by(curves,FIELDS).items()):
        calls = sites()[key]
        start = baseline[key]
        seq = sorted(group,key=lambda x:x["prefix"])
        assert [x["prefix"] for x in seq]==list(range(1,len(calls)+1))
        for x,site in zip(seq,calls,strict=True):
            k = x["prefix"]
            pred, mult = forecast(calls,k,start)
            contrast.append(dict(**x, site=site["name"], width=site["width"], old0=start,
                                 add_pct=pred, first_pct=mult,
                                 usable=int(x["valid"] and x["stable"] and all(c["valid"] for c in calls[:k])),
                                 add_abs=abs(pred-x["pct"]), first_abs=abs(mult-x["pct"])))
        for col in ("classification","at2","curve"):
            totals.append(dict(zip(FIELDS,key), method=col, n=len(seq), **shape([v[col] for v in seq])))
    return contrast, totals


def analyze(folder, smoke=False):
    output = [[] for _ in range(6)]
    for m in MODELS:
        for r in range(1 if smoke else 3):
            for target,source in zip(output,parse(folder,m,r,smoke),strict=True):
                target.extend(source)
    timings, local, graphs, marks, errors, inputs = output
    count_requests = 1 if smoke else N*3
    assert len(inputs)==len(sites())*count_requests
    assert len(timings)==sum(count(key)+1 for key in sites())*count_requests
    assert all(len(z)==len(set(v["sha"] for v in z)) for z in by(inputs,FIELDS).values())
    results = dict(local=local, graphs=graphs, inputs=inputs, checks=marks, failures=errors)
    print("Check",len(marks),"arm requests",sum(1-t["valid"] for t in marks),"invalid",
          Counter(q["test"] for q in errors))
    print("Kernels",len(local),"launches",Counter(q["cross_exact"] for q in local))
    if not smoke:
        req = [v for t in timings for a,b in product(ORIGINS,BASES) for v in paired(t,a,b)]
        runs,estimates = summarize(req)
        trajectory,summary = paths(estimates,runs)
        results.update(pairs=req,runs=runs,estimates=estimates,curves=trajectory,summary=summary)
        for x in summary:
            if x["method"]=="classification":
                print(*[x[k] for k in FIELDS], x["first"], x["all"], x["first_gain"],x["permanent"])
    return results


def main(root=RESULTS,dest=ROOT):
    for suffix,rows in analyze(root/"gn_prefix").items():
        name = dest/f"gn_prefix_{suffix}.csv"
        if rows:
            write_csv(name,rows)
        else:
            assert suffix=="failures"
            name.write_text("model,size,batch,run,request,phase,arm,when,test\n")


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args = cli.parse_args()
    analyze(args.smoke,True) if args.smoke else main()
