"""Transfer of the framework development gates to unmodified real classifier operands."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean,median

from .build import RESULTS
from .design import read
from .framework_design import grid
from .graph_report import ROOT,by
from .stats import lower_rank,median_indices,write_csv
from .vtrace_check import panel,preflight
from .vtrace_design import PHASES,TYPES,sites

KEY=("pr","op","model","site","first","example","m","n","dtype","batch","input")
FACTOR=15728*2*2*2*3
RANK=lower_rank(31,FACTOR)
assert RANK==2
# For the shared fixed bootstrap seed at 31 blocks, both interpolation
# endpoints land on the same rank. Test against the general stats.pair.
ranks=sorted(median_indices(31))
assert [ranks[j] for j in (249,250,9749,9750)]==[10,10,20,20]


def pair31(x,y):
    assert len(x)==len(y)==31
    ratios=sorted(b/a for a,b in zip(x,y))
    gaps=sorted(b-a for a,b in zip(x,y))
    return dict(old_us=median(x),new_us=median(y),ratio=ratios[15],delta=gaps[15],
                lo=ratios[10],hi=ratios[20],delta_lo=gaps[10],delta_hi=gaps[20],
                lower=ratios[RANK-1],upper=ratios[-RANK],floor=gaps[RANK-1])


def paired(q,samples):
    for phase,z in samples.items():
        aa=pair31(z["old"],z["aa"])
        normal=pair31(z["old"],z["new"])
        alt=pair31(z["aa"],z["new"])
        yield dict(**{k:q[k] for k in KEY},phase=phase,run=q["run"],aa=aa["ratio"],aa_delta=aa["delta"],
                   stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                   **normal,**{"other_"+k:v for k,v in alt.items()})


@lru_cache(maxsize=None)
def prior(pr):
    return {(t["m"],t["n"],t["t"]) for t in grid(pr) if t["inner"]==1}


def label(ready,stable,lo,hi):
    if not ready:
        return "invalid"
    if not stable:
        return "unstable"
    if lo>1.20:
        return "loss"
    if hi<1/1.10:
        return "gain"
    return "other"


def verdict(record,stamps,phase):
    r={t["run"]:t for t in stamps}
    assert len(r)==len(stamps)
    a=record[0]
    assert [x["run"] for x in record]==[0,1,2]
    assert all((v["status"]=="ready")==(v["run"] in r) for v in record)
    screen=r.get(0,{})
    ready=len(r)==3
    stable=ready and all(r[j]["stable"] for j in (1,2))
    alarm=screen.get("ratio",0)>1.20
    meta={}
    if ready:
        for k,fn in (("lo",min),("hi",max),("delta_lo",min),("lower",min),("upper",max),("floor",min)):
            meta[k]=fn(r[i][s+k] for i,s in product((1,2),("","other_")))
        for k in ("ratio","old_us","new_us","delta"):
            meta[k]=mean(r[i][k] for i in (1,2))
        assert len({t["old_launch"] for t in record})==len({t["new_launch"] for t in record})==1
        meta.update(same_path=int(a["old_path"]==a["new_path"]),same_launch=int(a["old_launch"]==a["new_launch"]),
                    ordinary=int(all(t[j+"_conventional"] for j in ("old","new") for t in record)),
                    distribution=int(all(t[j+"_distribution"] is not False for j in ("old","new") for t in record)))
    decision=label(ready,stable,meta.get("lo"),meta.get("hi"))
    strict=label(ready,stable,meta.get("lower"),meta.get("upper"))
    assert strict!="loss" or decision=="loss"
    return dict(phase=phase,valid=int(ready),stable=int(stable),label=decision,strict=strict,alarm=int(alarm),
                joint=int(alarm and decision=="loss"),loss2=int(decision=="loss" and meta["delta_lo"]>2),
                strict2=int(strict=="loss" and meta["floor"]>2),ratio0=screen.get("ratio"),
                setup0=a.get("setup"),time0=a.get("cost"),**meta)


def collapse(records,samples,graph):
    runmap=by(samples,(*KEY,"phase"))
    index={int(q["pr"]):q for q in graph}
    for values,items in sorted(by(records,KEY).items()):
        q=dict(zip(KEY,values))
        before=index[q["pr"]]
        v=sites()[q["site"]]
        header=dict(**q,project=before["project"],gate=int(before["primary"]),
                    prior_complete=int(before["complete"]),prior_harm=before["harm"],
                    used=int((q["m"],q["n"],q["dtype"]) in prior(q["pr"])),
                    models=v["models"],frequency=v["frequency"],source=v["source"],
                    reason="|".join(t["status"] for t in items))
        for phase in PHASES:
            yield dict(**header,**verdict(items,runmap.pop((*values,phase),[]),phase))
    assert not runmap


def outcome(group):
    violations=sum(t["label"]=="loss" for t in group)
    complete=all(t["stable"] for t in group)
    return "positive" if violations else "negative" if complete else "unknown"


def describe(group):
    measures=[t["ratio"] for t in group if t["stable"]]
    hist=Counter(t["label"] for t in group)
    return dict(n=len(group),models=len({t["model"] for t in group}),truth=outcome(group),
                **{x:hist[x] for x in ("loss","gain","other","unstable","invalid")},
                confirmations=sum(t["strict"]=="loss" for t in group),
                **{x:sum(t[x] for t in group) for x in ("alarm","joint","loss2","strict2","used")},
                ratio=median(measures) if measures else None,low=min(measures,default=None),
                high=max(measures,default=None),
                coverage=sum(t["stable"] for t in group),
                changed=sum(t["stable"] and not t["same_launch"] for t in group),
                harmed_changed=sum(t["label"]=="loss" and not t["same_launch"] for t in group),
                representative=sum(t["example"] and t["label"]=="loss" for t in group),
                conventional=sum(t.get("ordinary",0) for t in group),
                distribution=sum(t.get("distribution",0) for t in group))


def aggregate(rows):
    fields=("pr","project","op","phase","input","batch","gate","prior_complete","prior_harm")
    for k,group in sorted(by(rows,fields).items()):
        for dt in ("all",*TYPES):
            part=group if dt=="all" else [t for t in group if t["dtype"]==dt]
            for menu,q in (("all",part),("fresh",[t for t in part if not t["used"]]),
                           ("standard",[t for t in part if t["dtype"]!="f16" or t["model"] not in ("g01p","g01n")])):
                if q:
                    yield dict(**dict(zip(fields,k)),dtype=dt,menu=menu,**describe(q))


def matched(rows):
    keys=("pr","project","op","phase","dtype","model","site","n","gate")
    for k,group in sorted(by([t for t in rows if t["example"]],keys).items()):
        seen={(t["input"],t["batch"]):t for t in group}
        assert len(group)==len(seen)==4
        for test,a,b in (("input1",("control",1),("real",1)),("input16",("control",16),("real",16)),
                         ("batch",("real",1),("real",16))):
            l,r=seen[a],seen[b]
            valid=int(l["stable"] and r["stable"])
            yield dict(**dict(zip(keys,k)),test=test,valid=valid,m=l["m"],m2=r["m"],
                       left=l["label"],right=r["label"],lstrict=l["strict"],rstrict=r["strict"],
                       lratio=l.get("ratio"),rratio=r.get("ratio"),
                       reversal=int({l["label"],r["label"]}=={"gain","loss"}),
                       shift=r["ratio"]/l["ratio"] if valid else None)


def repeated(rows):
    keys=("pr","op","phase","dtype","first","m","n","gate")
    for k,group in sorted(by([t for t in rows if t["input"]=="real" and t["batch"]==1],keys).items()):
        head,=[t for t in group if t["example"]]
        assert head["site"]==head["first"] and len(group)==head["frequency"]
        dimensions=dict(zip(keys,k))
        # The shape uses n for columns. The summary uses n for site count.
        dimensions["width"]=dimensions.pop("n")
        yield dict(**dimensions,lead=head["label"],lead_joint=head["joint"],**describe(group))


def report(root=RESULTS,dest=ROOT):
    from . import vtrace_pairs
    comparisons=[]
    runs=[]
    checks=[]
    settings=[]
    for r in range(3):
        trials,meta=panel(root/"vtrace",r,root)
        settings.extend(meta)
        comparisons.extend(vtrace_pairs.samples(trials))
        for row,times in trials:
            checks.append(row)
            runs.extend(paired(row,times))
    graph=[q for q in read(dest/"framework_changes.csv") if q["phase"]=="graph"]
    assert len(graph)==40
    cases=list(collapse(checks,runs,graph))
    pairs=list(matched(cases))
    reps=list(repeated(cases))
    vtrace_pairs.publish(comparisons,pairs,dest)
    assert len(checks)==47184 and len(cases)==31456 and len(pairs)==7488 and len(reps)==2496
    for name,table in dict(settings=settings,checks=checks,runs=runs,cases=cases,changes=list(aggregate(cases)),
                           matched=pairs,repeats=reps).items():
        write_csv(dest/f"vtrace_{name}.csv",table)
    print(len(checks),"attempts",len(cases),"workloads with timing scope",len(pairs),"paired conditions")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        report()
