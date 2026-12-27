"""Summarize each historical TopK intervention on real model inputs."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean,median

from .build import RESULTS
from .graph_report import ROOT,by
from .proposal_check import parse
from .proposal_design import ALL,CASES,LEVELS,LOCAL,PREP
from .stats import lower_rank,write_csv

SPEC=("model","mode","setting","scope","phase","level","arm","base")
MARGINS=(1,2,5)


def preflight(folder):
    total=n=0
    status=Counter()
    for group,r in product(CASES,range(3)):
        for m,loc,_,_ in parse(group,r,True,folder):
            status[m["mode"],m["precision"],m["indices_new"],m["exact_new"]]+=1
            n+=len(loc)
            total+=1
    assert total==54 and n==234
    print(total,"settings",n,"levels",dict(status))


def metrics(x,y):
    return dict(old_us=median(x),new_us=median(y),
                delta=median(b-a for a,b in zip(x,y,strict=True)),
                ratio=median(b/a for a,b in zip(x,y,strict=True)))


def measurements(m,scope,phase,samples,level=-1):
    historical=LOCAL if level>=0 else ALL
    assert set(samples)==set(historical)
    item={k:m[k] for k in ("run","pos","group","model","mode","setting","cap","slot","image_id")}
    for a in historical:
        if a=="old":
            continue
        bases=["old"]
        if a!="aa":
            bases.append("aa")
        if a=="new":
            bases.append("cap")
        for base in bases:
            def contract(tag):
                if level>=0:
                    return bool(m["same_"+tag])
                return m["indices_"+tag] and (scope!="detector" or m["exact_"+tag])
            ok=int(contract(a) and contract(base))
            yield dict(**item,scope=scope,phase=phase,level=level,arm=a,base=base,valid=ok,
                       **metrics(samples[base],samples[a]))


def runs(values):
    k=lower_rank(12,1,.025)
    assert k==3
    for keys,group in sorted(by(values,(*SPEC,"run")).items()):
        assert len(group)==len({t["slot"] for t in group})==12
        ratios=sorted(t["ratio"] for t in group)
        yield dict(**dict(zip((*SPEC,"run"),keys)),lo=ratios[k-1],hi=ratios[-k],n=len(group),
                   valid=sum(t["valid"] for t in group),
                   **{field:median(t[field] for t in group) for field in ("ratio","delta","old_us","new_us")})


def classify(valid,drift,lo,hi,h,l):
    if not valid:
        return "invalid"
    if not drift:
        return "unstable"
    if lo>h:
        return "loss"
    if hi<l:
        return "gain"
    if l<lo and hi<h:
        return "bounded"
    return "unresolved"


def decisions(series):
    for cond,items in sorted(by(series,SPEC[:-2]).items()):
        t=dict(zip(SPEC[:-2],cond,strict=True))
        detector=t["scope"]=="detector"
        arms=LOCAL if t["level"]>=0 else ALL
        allruns={(v["arm"],v["base"],v["run"]):v for v in items}
        assert len(allruns)==len(items)==3*(len(arms)-1)*2
        aa=[allruns["aa","old",r] for r in (1,2)]
        stable=all(.99<x["ratio"]<1.01 if detector else
                   (1/1.05<=x["ratio"]<=1.05 or abs(x["delta"])<2) for x in aa)
        for a,b in [*((key,"old") for key in arms if key not in ("aa","old")),("new","cap")]:
            bases=("old","aa") if b=="old" else ("cap",)
            chosen=[allruns[a,base,r] for r in (1,2) for base in bases]
            complete=all(allruns[a,base,r]["valid"]==12 for r in range(3) for base in bases)
            lo,hi=min(q["lo"] for q in chosen),max(q["hi"] for q in chosen)
            label={}
            for m in MARGINS:
                h,l=((1+m/100,1-m/100) if detector else (1.20,1/1.10))
                label["decision"+str(m)]=classify(complete,stable,lo,hi,h,l)
            base_values=[allruns[a,b,r] for r in (1,2)]
            yield dict(**t,arm=a,base=b,stable=int(stable),aa1=aa[0]["ratio"],aa2=aa[1]["ratio"],
                       valid=int(complete),matched=sum(allruns[a,b,r]["valid"] for r in range(3)),
                       lo=lo,hi=hi,**label,**{f:mean(q[f] for q in base_values)
                                         for f in ("ratio","old_us","new_us","delta")},
                       **{"ratio"+str(r):allruns[a,b,r]["ratio"] for r in range(3)})


def transport(measures):
    keys=("group","model","mode","run","setting","cap","slot","image_id")
    for values,rows in sorted(by(measures,keys).items()):
        z=dict(zip(keys,values))
        lookup={(v["scope"],v["phase"],v["level"],v["arm"]):v for v in rows if v["base"]=="old"}
        final=lookup["detector","wall",-1,"new"]
        first=lookup["detector","wall",-1,"first"]
        rest=lookup["detector","wall",-1,"rest"]
        n=LEVELS[z["model"]]
        for phase in PREP:
            sites=[lookup["level",phase,i,"new"] for i in range(n)]
            select=lookup["selector",phase,-1,"new"]
            a,b,c=sum(t["delta"] for t in sites),select["delta"],final["delta"]
            yield dict(**z,phase=phase,sites=n,valid=int(all(t["valid"] for t in (*sites,select,first,rest,final))),
                       old_us=final["old_us"],local_us=a,selector_us=b,detector_us=c,
                       first_us=first["delta"],rest_us=rest["delta"],first_level_us=sites[0]["delta"],
                       residual_us=c-first["delta"]-rest["delta"],
                       local_pct=100*a/final["old_us"],selector_pct=100*b/final["old_us"],
                       observed_pct=100*(final["ratio"]-1))


def totals(summary):
    for v,items in sorted(by(summary,("scope","phase","arm","base")).items()):
        for m in MARGINS if v[0]=="detector" else (1,):
            d=Counter(t["decision"+str(m)] for t in items)
            q=[t["ratio"] for t in items if t["valid"] and t["stable"]]
            yield dict(scope=v[0],phase=v[1],arm=v[2],base=v[3],margin=m,n=len(items),
                       **{j:d[j] for j in ("loss","gain","bounded","unresolved","invalid","unstable")},
                       median=median(q) if q else None,low=min(q,default=None),high=max(q,default=None))


def report(root=RESULTS,dest=ROOT):
    inputs=[]
    levels=[]
    times=[]
    same={}
    for group,r in product(CASES,range(3)):
        for m,loc,seq,full in parse(group,r,False,root=root):
            inputs.append(m)
            assert same.setdefault(m["slot"],m["image"])==m["image"]
            for q,events,_ in loc:
                levels.append(q)
                for phase in PREP:
                    times.extend(measurements(q,"level",phase,events[phase],q["level"]))
            for phase in PREP:
                times.extend(measurements(m,"selector",phase,seq[phase]))
            times.extend(measurements(m,"detector","wall",full))
    assert len(inputs)==648 and len(same)==len(set(same.values()))==36
    assert len(levels)==2808
    clusters=list(runs(times))
    summary=list(decisions(clusters))
    matches=list(transport(times))
    assert len(matches)==1296
    for suffix,items in dict(images=inputs,levels=levels,observations=times,runs=clusters,summary=summary,
                              transport=matches,totals=list(totals(summary))).items():
        write_csv(dest/f"proposals_{suffix}.csv",items)
    print(len(inputs),"detector predictions",len(levels),"isolated comparisons",len(summary),"decisions")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",type=Path)
    a=parser.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        report()
