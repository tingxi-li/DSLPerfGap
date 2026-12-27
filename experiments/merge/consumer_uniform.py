"""Retest the directional statements across every fixed group and denominator."""
from collections import Counter,defaultdict
from itertools import chain
from statistics import median
from math import isclose

from .build import RESULTS
from .consumer_inputs import BASES,TOP,prior,supplemental
from .consumer_signs import DIRECTIONS,paired,classify
from .design import read
from .graph_report import ROOT
from .stats import write_csv

GROUPS={11053:7,46170:7,122970:3,72225:9,38602:9,**{p:9 for p in TOP}}
SIZES={11053:21,46170:21,122970:15,72225:21,38602:21,**{p:15 for p in TOP}}
LEVELS=("all_medians","uniform","every_block")


def inventory(observations):
    groups=defaultdict(list)
    for p,m,s,r,j,u in observations:
        n=SIZES.get(p,31)
        assert len(u["new"])==n and r in (1,2)
        for name in BASES:
            row=dict(pr=p,model=m,setting=s,run=r,request=j,base=name)
            groups[p,m,s].append(dict(**row,**paired(u[name],u["new"])))
    return groups


def settings(records,groups):
    for u in records:
        p,m,s=int(u["pr"]),u["model"],u["setting"]
        rows=groups.pop((p,m,s),[])
        scheduled=GROUPS.get(p,1)*4
        k={(t["run"],t["base"],t["request"]) for t in rows}
        assert len(k)==len(rows)<=scheduled
        assert len(rows)==scheduled or u["status"]=="invalid"
        if len(rows)!=scheduled:
            assert u["eligible"]=="0"
            ev=classify(u["status"],[])
        else:
            for r in (1,2):
                for base in BASES:
                    assert sum((x["run"],x["base"])==(r,base) for x in rows)==scheduled//4
            if int(u["eligible"]):
                centers=[median(t["middle"] for t in rows if (t["run"],t["base"])==(r,"old")) for r in (1,2)]
                expect=sum(centers)/2
                assert isclose(float(u["ratio"]),expect,rel_tol=1e-10,abs_tol=1e-10),(p,m,s,u["ratio"],expect)
            ev=classify(u["status"],rows)
        out={key:u[key] for key in ("url","study","model","setting","eligible","status","ratio","table")}
        yield dict(pr=p,**out,scheduled=scheduled,components=len(rows),**ev)
    assert not groups


def counts(rows):
    c=Counter(t["status"] for t in rows)
    out=dict(settings=len(rows),eligible=sum(int(t["eligible"]) for t in rows))
    for status in ("loss","gain","bounded","unresolved","invalid","unstable"):
        out[status]=c[status]
    for k in DIRECTIONS:
        for stage in LEVELS:
            name=k+"_"+stage
            out[name]=sum(t[name] for t in rows)
        for reason in ("median","signs"):
            out[k+"_fails_"+reason]=sum((t["status"],t["reason"])==(k,reason) for t in rows)
        a,b,d=[out[k+"_"+stage] for stage in LEVELS]
        assert c[k]==out[k+"_fails_median"]+a and a==out[k+"_fails_signs"]+b and a>=b>=d>=0
    return out


def changes(items,panels):
    for u in panels:
        p=int(u["pr"])
        cases=[x for x in items if x["pr"]==p]
        result=counts(cases)
        assert len(cases)==int(u["settings"]) and result["loss"]==int(u["loss"])
        yield dict(pr=p,op=u["op"],sample=u["sample"],study=u["study"],held=int(bool(int(u["held_loss"]))),
                   edited=int(bool(int(u["edited_loss"]))),**result)


def totals(prs,items):
    for key in ("original","complement","all"):
        g=[x for x in prs if key=="all" or (key=="original")==bool(x["held"])]
        assert g
        labels={x["pr"] for x in g}
        result=counts([x for x in items if x["pr"] in labels])
        for suffix in ("",*("_"+t for t in LEVELS)):
            def match(x,k="loss"):
                return x[k+suffix]>0
            for k in DIRECTIONS:
                result[k+suffix+"_prs"]=sum(match(x,k) for x in g)
            result["both"+suffix+"_prs"]=sum(match(x) and match(x,"gain") for x in g)
            for loc in ("held","edited"):
                result[loc+suffix+"_prs"]=sum(match(x) and x[loc] for x in g)
            result["neither"+suffix+"_prs"]=sum(match(x) and not (x["edited"] or x["held"]) for x in g)
        yield dict(group=key,prs=len(labels),**result)


def main(root=RESULTS,folder=ROOT):
    ledger=read(folder/"consumer_settings.csv")
    data=read(folder/"consumer_changes.csv")
    assert len(data)==17 and len(ledger)==624
    g=inventory(chain(prior(root),supplemental(root)))
    rows=[q for k,t in sorted(g.items()) for q in sorted(t,key=lambda w:(w["run"],w["request"],w["base"]))]
    v=list(settings(ledger,g))
    assert sum(t["scheduled"] for t in v)==17920
    panel=list(changes(v,data))
    summary=list(totals(panel,v))
    for k,a in (("signs",rows),("settings",v),("changes",panel),("panels",summary)):
        write_csv(folder/f"consumer_uniform_{k}.csv",a)
        print(k,len(a))
    for t in summary:
        print(t["group"],t["loss"],"primary losses",t["loss_uniform"],"uniform losses in",t["loss_uniform_prs"],"PRs")


if __name__=="__main__":
    main()
