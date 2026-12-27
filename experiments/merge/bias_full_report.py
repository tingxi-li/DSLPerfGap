"""Paired, deployment-level decisions for recorded plans and byte-identical predictions."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean,median
import re

from . import bias_panels
from .bias_check import check_time,header,plans
from .bias_design import (ARMS,BATCHES,BLOCKS,CACHED,DTYPES,PREP,REPS,batch_order,check,dtype_order,
                          indices,models,sequence,sites)
from .bias_nodes import check_assignments
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,lower_rank,pair,write_csv

MARGINS=(1,2,5)
HISTORICAL=[a for a in ARMS if a not in ("old","aa")]
ALTERNATIVES=("narrow","grid","screen","frequent","positive")
PAIRS=[(a,"old") for a in ("aa",*HISTORICAL)]+[(a,"aa") for a in HISTORICAL]+[(a,"new") for a in ALTERNATIVES]


def parse(key,r,folder,smoke=False,root=RESULTS,source=None):
    raw=data(folder/f"{key}-{r}.jsonl.gz")
    header(raw,key,r,"full",smoke,root)
    link,chosen,obs=source if source else plans(key,root)
    d=raw[2]
    assert d["kind"]=="source" and d["process_zero"]==link and d["choices"]==chosen
    assert raw[-2]["settings"]==4 and raw[-2]["panels"]==8
    stream=iter(raw[3:-2])
    for dt in dtype_order(key,r,"full"):
        for batch in batch_order(key,r,dt):
            compared={}
            for panel in bias_panels.sequence(key,r,batch,dt):
                names=bias_panels.PANELS[panel]
                f=dict(model=key,run=r,dtype=dt,batch=batch,panel=panel)

                def get(kind,extra=None):
                    z=next(stream)
                    assert z["kind"]==kind and all(z[k]==v for k,v in f.items())
                    if extra is not None:
                        assert z["request"]==extra
                    return z

                reqs=sequence(key,r,batch,dt)
                reqs=reqs[:1] if smoke else reqs
                a=get("setting")
                assert a["images"]==reqs and a["choice"]==chosen[dt]
                count=len(sites(key))
                cache=key in CACHED
                warm=0 if cache else count
                assert a["warm"]==warm and a["hashes"]==[t["hashes"] for t in obs[dt]]
                nodes={}
                plan=chosen[dt]["plans"]
                for _ in names:
                    q=get("direct")
                    t=get("graph")
                    name=q["arm"]
                    assert t["arm"]==name and name not in nodes and name in names
                    assert q["sites"]==count and q["exact"] and q["final"]
                    nodes[name]=t["info"]
                check_assignments(plan,nodes,[v["nodes"] for v in obs[dt]])
                setup=get("setup")
                assert setup["elapsed"]>0
                requests=[]
                for p in reqs:
                    start=get("input",p)
                    assert start["ids"]==indices(r)[p][:batch] and start["constant"] and start["warm"]==warm
                    assert re.fullmatch("[a-f0-9]{64}",start["image"])
                    hashes=[]
                    samples=None
                    for stage in ("before","after"):
                        q=get("check",p)
                        assert q["stage"]==stage and set(q["equal"])==set(q["top"])==set(names)
                        assert all(q["equal"].values()) and all(t==batch for t in q["top"].values())
                        assert re.fullmatch("[a-f0-9]{64}",q["reference"])
                        hashes.append(q["reference"])
                        if stage=="before" and not smoke:
                            samples=check_time(get("time",p),names,"full",None,1,BLOCKS)
                    assert hashes[0]==hashes[1]
                    detail=dict(**f,request=p,image=start["image"],ids="|".join(map(str,start["ids"])),
                                reference=hashes[0],warm=warm,cache=int(cache),exact=len(names),matches=batch*len(names))
                    assertion=(detail["image"],detail["reference"],detail["ids"])
                    assert compared.setdefault(p,assertion)==assertion
                    requests.append((detail,samples))
                end=get("finish")
                yield dict(**f,cache=int(cache),sites=count,warm=warm,elapsed=end["elapsed"],
                           setup=setup["elapsed"],peak=end["allocated"]),nodes,plan,requests
            assert len(compared)==len(reqs)
    assert not list(stream)


def preflight(folder):
    check()
    parts=[p for key in models() for p in parse(key,3,folder,True)]
    assert len(parts)==128
    print("settings",len(parts)//2,"panels",len(parts),"first fill",sum(p[0]["cache"] for p in parts)//2)


def process(records):
    """Order inference across image groups, not across the 21 blocks."""
    identity=("model","dtype","batch","cache","run","arm","base","panel")
    for values,items in sorted(by(records,identity).items()):
        assert sorted(t["request"] for t in items)==list(range(REPS))
        j=lower_rank(REPS,1,.025)
        assert j==2 and REPS==9
        rel=sorted(t["pct"] for t in items)
        yield dict(**dict(zip(identity,values)),pct=median(rel),lo=rel[j-1],hi=rel[-j],
                   old_us=median(t["old_us"] for t in items),new_us=median(t["new_us"] for t in items),
                   delta=median(t["delta"] for t in items),point_min=rel[0],point_max=rel[-1])


def classify(lo,hi,stable,margin):
    if not stable:
        return "unstable"
    if lo>margin:
        return "loss"
    if hi<-margin:
        return "gain"
    if -margin<lo and hi<margin:
        return "bounded"
    return "unresolved"


def outcomes(runs):
    for (k,dt,b),series in sorted(by(runs,("model","dtype","batch")).items()):
        seen={(t["panel"],t["arm"],t["base"],t["run"]):t for t in series}
        assert len(series)==len(seen)==(len(PAIRS)+3)*3
        assert set(seen)=={(part,arm,base,r) for part,arms in bias_panels.PANELS.items()
                           for arm,base in PAIRS if arm in arms and base in arms for r in range(3)}
        for which,arms,baselines in (("old",HISTORICAL,("old","aa")),("new",ALTERNATIVES,("new",))):
            for a in arms:
                part=bias_panels.panel(a)
                group={(arm,base,r):v for (p,arm,base,r),v in seen.items() if p==part}
                drift=max(abs(group["aa","old",r]["pct"]) for r in (1,2))
                selected=[group[a,base,r] for base in baselines for r in (1,2)]
                lo,hi=min(t["lo"] for t in selected),max(t["hi"] for t in selected)
                primary=[group[a,which,r] for r in (1,2)]
                decisions={"label"+str(m):classify(lo,hi,drift<1,m) for m in MARGINS}
                output=dict(model=k,dtype=dt,batch=b,cache=int(k in CACHED),arm=a,base=which,panel=part,
                            drift=drift,stable=int(drift<1),lo=lo,hi=hi,**decisions,
                            **{s:mean(t[s] for t in primary) for s in ("pct","delta","old_us","new_us")})
                for r in range(3):
                    for s in ("pct","lo","hi","delta"):
                        output[s+str(r)]=group[a,which,r][s]
                yield output


def subsets(rows):
    for name in ("live","cache","fp32","fp16","batch1","batch16"):
        group=[t for t in rows if (t["cache"]==int(name=="cache") and name in ("cache","live")) or
               (not t["cache"] and (t["dtype"]==name or name=="batch"+str(t["batch"])))]
        if group:
            yield name,group


def totals(items):
    for (arm,base),series in sorted(by(items,("arm","base")).items()):
        for name,bag in subsets(series):
            for m in MARGINS:
                hist=Counter(t["label"+str(m)] for t in bag)
                good=[t["pct"] for t in bag if t["stable"]]
                yield dict(arm=arm,base=base,margin=m,subset=name,n=len(bag),
                           **{k:hist[k] for k in ("loss","gain","bounded","unresolved","unstable")},
                           median=median(good) if good else None,
                           low=min(good,default=None),high=max(good,default=None))


def forecasts(summary,cases):
    look=by(cases,("model","dtype","phase"))
    for t in summary:
        if t["base"]!="old" or t["arm"]!="new":
            continue
        for phase in PREP:
            measurements=sorted(look[t["model"],t["dtype"],phase],key=lambda v:int(v["site"]))
            assert len(measurements)==len(sites(t["model"]))
            x=[float(q["delta0"]) for q in measurements]
            for rule,total in (("first",x[0]*len(x)),("sites",sum(x))):
                estimate=100*total/t["old_us"]
                error=estimate-t["pct"]
                yield dict(model=t["model"],dtype=t["dtype"],cache=t["cache"],batch=t["batch"],
                           phase=phase,rule=rule,stable=t["stable"],delta=total,observed=t["delta"],
                           pct=t["pct"],prediction=estimate,error=error,absolute=abs(error),
                           label=t["label1"],sites=len(x))


def strategies(summary,evaluated):
    look={(t["model"],t["dtype"],t["batch"]):t for t in summary if t["base"]=="old" and t["arm"]=="new"}
    for item in evaluated:
        for b in BATCHES:
            outcome=look[item["model"],item["dtype"],b]
            alarm=float(item["alarm"])
            code=outcome["label1"]
            yield dict(model=outcome["model"],batch=b,cache=outcome["cache"],dtype=outcome["dtype"],
                       policy=item["policy"],budget=int(item["budget"]),alarm=alarm,label=code,
                       harm=int(code=="loss"),miss=(1-alarm)*(code=="loss"),hit=alarm*(code=="loss"),
                       unnecessary=alarm*(code in ("gain","bounded")),
                       ambiguous=alarm*(code in ("unstable","unresolved")),
                       tried=float(item["tried"]),seconds=float(item["seconds"]))


def budget_tables(results):
    for (policy,k),bag in sorted(by(results,("policy","budget")).items()):
        for name,group in subsets(bag):
            totals={s:sum(t[s] for t in group) for s in ("alarm","harm","miss","hit","unnecessary","ambiguous","tried","seconds")}
            yield dict(subset=name,policy=policy,budget=k,n=len(group),**totals)


def report(root=RESULTS,dest=ROOT):
    check()
    checks,graphs,requests=[],[],[]
    for k in models():
        source=plans(k,root)
        for r in range(3):
            for meta,nodes,assignment,group in parse(k,r,root/"bias_full",root=root,source=source):
                for a in bias_panels.PANELS[meta["panel"]]:
                    v=nodes[a]
                    graphs.append(dict(**meta,arm=a,targets=len(v["target"]),nodes=v["total"],other=v["other"],
                        nontarget=v["nontarget"],positions="|".join(assignment[a]),
                        merged=sum(t in ("new","grid") for t in assignment[a])))
                for q,s in group:
                    checks.append(q)
                    for a,base in PAIRS:
                        if a not in s or base not in s:
                            continue
                        stats=pair(s[base],s[a])
                        requests.append(dict(**q,arm=a,base=base,pct=100*(stats["ratio"]-1),**stats))
    assert len(checks)==len(models())*len(DTYPES)*len(BATCHES)*REPS*3*2
    runs=list(process(requests))
    summary=list(outcomes(runs))
    inputs=[t for t in read(dest/"bias_local_cases.csv") if t["arm"]=="new"]
    predictions=list(forecasts(summary,inputs))
    transfers=list(strategies(summary,read(dest/"bias_local_budget.csv")))
    for name,items in dict(checks=checks,graphs=graphs,requests=requests,runs=runs,summary=summary,
        outcomes=list(totals(summary)),forecasts=predictions,transfer=transfers,budgets=list(budget_tables(transfers))).items():
        write_csv(dest/f"bias_full_{name}.csv",items)
    print(len(checks),"inputs",len(graphs),"graphs",len(summary),"contrasts")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        report()
