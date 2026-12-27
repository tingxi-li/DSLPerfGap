"""Link real first-site, first-only and all replacements under two old denominators."""
from collections import Counter
from dataclasses import asdict
from statistics import median,mean

import numpy as np

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .later_contexts import NAMES,menu,timed,validation
from .stats import interval,write_csv
from .transfer import CATEGORIES,DIRECTIONS,classify,threshold
from .zoo_report import percentile

EFFECTS=(*CATEGORIES,"growth","growth_gain","growth_loss")
RULES=("primary","floor","margin2")


def bounds(groups):
    """A single observed input has a block interval. With more inputs cluster by request."""
    assert len(groups)>0 and all(v.ndim==1 and len(v)%2==1 and np.isfinite(v).all() for v in groups)
    if len(groups)==1:
        return interval(groups[0])
    summary=percentile([float(np.median(v)) for v in groups])
    return tuple(summary[tag] for tag in ("ratio","lo","hi"))


def readings(inputs,kind):
    keys={k for k in ("local","one","full","extra") if (kind=="local")== (k=="local")}
    for base in ("old","aa"):
        for effect in sorted(keys):
            yield summarize(inputs,base,effect)
    yield summarize(inputs,"old","aa_"+kind)


def summarize(inputs,base,effect):
    first,last={
        "local":(base,"new"),"one":(base,"first"),"full":(base,"new"),"extra":("first","new"),
        "aa_local":("old","aa"),"aa_model":("old","aa")
    }[effect]
    num,den,ratios,gaps=[],[],[],[]
    for _,obs in inputs:
        x,y,g=(np.asarray(obs[k],dtype=float) for k in (first,last,base))
        assert x.shape==y.shape==g.shape and min(x)>0 and min(y)>0 and min(g)>0
        num.append(y)
        den.append(x)
        gaps.append(y-x)
        ratios.append(100*(y-x)/g if effect=="extra" else y/x)
    point,lo,hi=bounds(ratios)
    gap,low,high=bounds(gaps)
    return dict(base=base,effect=effect,n=len(inputs),blocks=len(den[0]),left=first,right=last,
                left_us=median(float(np.median(x)) for x in den),right_us=median(float(np.median(x)) for x in num),
                ratio=point,lo=lo,hi=hi,delta=gap,low_us=low,high_us=high)


def process(c,r,root):
    old=list(timed(root,c,r,True))
    entire=list(timed(root,c,r,False))
    assert len(old)==c.local_inputs and len(entire)==c.requests
    if c.local_inputs==c.requests and c.local_inputs>1:
        assert {t[0] for t in old}=={t[0] for t in entire}
    for y in (*readings(old,"local"),*readings(entire,"model")):
        yield dict(case=c.case,pr=c.pr,study=c.study,model=c.model,index=c.index,run=r,**y)


def category(lo,hi,margin):
    assert 0<lo<=hi
    if hi<1-margin:
        return "faster"
    if lo>1+margin:
        return "slower"
    if lo>=1-margin and hi<=1+margin:
        return "inside"
    return "unresolved"


def describe(z):
    lookup={(v["base"],v["effect"],v["run"]):v for v in z}
    assert len(z)==len(lookup)==30
    params={}
    risks=[]
    for effect in ("local","one","full","extra"):
        all_rows=[lookup[b,effect,r] for b in ("old","aa") for r in (1,2)]
        primary=[v for v in all_rows if v["base"]=="old"]
        for key in ("left_us","right_us","ratio","delta"):
            params[effect+"_"+key]=mean(v[key] for v in primary)
        for key,f in (("lo",min),("hi",max)):
            params[effect+"_"+key]=f(v[key] for v in all_rows)
        if effect=="local":
            params["min_us"]=min(abs(v["delta"]) for v in all_rows)
    for scope in ("local","model"):
        c=[lookup["old","aa_"+scope,r] for r in (1,2)]
        params[scope+"_drift"]=max(abs(q["ratio"]-1) for q in c)
        if scope=="model":
            risk=params[scope+"_drift"]>=.01
        else:
            risk=any(abs(v["delta"])>=2 and max(v["ratio"],1/v["ratio"])>1.05 for v in c)
        params[scope+"_stable"]=int(not risk)
        risks.append(risk)
    params["stable"]=int(not any(risks))
    return params


def decision(signals,rule):
    margin=2 if rule=="margin2" else 1
    y=signals
    label=threshold(y["local_lo"],y["local_hi"])
    if rule=="floor" and y["min_us"]<2:
        label="other"
    local=dict(local=label)
    for k in ("one","full"):
        local[k]=category(y[k+"_lo"],y[k+"_hi"],margin/100)
    lo,hi=y["extra_lo"]/margin,y["extra_hi"]/margin
    flags=classify(label,local["one"],local["full"],lo,hi)
    s=DIRECTIONS.get(local["full"],0)
    growing=local["one"]==local["full"] and ((s>0 and lo>1) or (s<0 and hi< -1))
    flags.update(growth=int(growing),growth_gain=int(growing and s<0),growth_loss=int(growing and s>0))
    assert not growing or not flags["accumulated"]
    return {**local,**flags}


def cases(c,results,passed,parent):
    v=describe(results)
    good=all(passed)
    status="bypass" if not c.active else "invalid" if not good else "unstable" if not v["stable"] else "eligible"
    assert parent["eligible"]=="1"
    record=dict(case=c.case,**asdict(c),frame=NAMES[c.study],url=parent["url"],admitted=parent["admitted"],
                held=parent["harm"] if parent["admitted"]=="1" else "",status=status,valid=int(good),
                local_valid=int(passed[0]),one_valid=int(passed[1]),full_valid=int(passed[2]),**v)
    for r in RULES:
        row=dict(**record,rule=r)
        if status=="eligible":
            row.update(decision(v,r))
            if c.sites==1:
                assert row["one"]==row["full"] and not row["reversed"] and row["extra_ratio"]==0
        yield row


def summary(cases):
    for (rule,),q in sorted(by(cases,("rule",)).items()):
        selections=[("all","all",q)]
        for item in ("pr","study","frame","timer","admitted","held","scope"):
            selections.extend((item,str(k),z) for (k,),z in sorted(by(q,(item,)).items()) if str(k))
        for key,label,group in selections:
            good=[t for t in group if t["status"]=="eligible"]
            status=Counter(t["status"] for t in group)
            out=dict(rule=rule,subset=key,level=label,n=len(group),prs=len({t["url"] for t in group}),
                     eligible_prs=len({t["url"] for t in good}),models=len({t["model"] for t in good}),
                     **{state:status[state] for state in ("bypass","invalid","unstable","eligible")})
            for name in EFFECTS:
                out[name]=sum(t[name] for t in good)
                out[name+"_prs"]=len({t["url"] for t in good if t[name]})
            for stage in ("local","one","full"):
                for state in ("slower","faster","other","inside","unresolved"):
                    out[stage+"_"+state]=sum(t[stage]==state for t in good)
            yield out


def transitions(rows):
    for (rule,),q in sorted(by(rows,("rule",)).items()):
        good=[t for t in q if t["status"]=="eligible"]
        for source,start_values in (("one",("slower","faster","inside","unresolved")),
                                    ("local",("slower","faster","other"))):
            for start in start_values:
                g=[t for t in good if t[source]==start]
                for dest in ("one","full"):
                    if source==dest:
                        continue
                    for state in ("slower","faster","inside","unresolved"):
                        z=[t for t in g if t[dest]==state]
                        yield dict(rule=rule,source=source,start=start,dest=dest,end=state,n=len(g),
                                   settings=len(z),prs=len({t["url"] for t in z}))


def main(root=RESULTS,dest=ROOT):
    parents={(t["frame"],int(t["pr"])):t for t in read(dest/"frontier_inventory.csv")}
    runs=[]
    settings=[]
    for c in menu():
        row=[z for r in range(3) for z in process(c,r,root)]
        runs.extend(row)
        settings.extend(cases(c,row,validation(dest,c),parents[NAMES[c.study],c.pr]))
    totals=list(summary(settings))
    steps=list(transitions(settings))
    assert len(runs)==314*30 and len(settings)==314*3
    for name,t in (("runs",runs),("cases",settings),("summary",totals),("transitions",steps)):
        write_csv(dest/f"later_transfer_{name}.csv",t)
        print(name,len(t))
    print([(v["level"],v["eligible"],v["diluted"],v["accumulated"],v["reversed"]) for v in totals
           if v["rule"]=="primary" and v["subset"]=="pr"])


if __name__=="__main__":
    main()
