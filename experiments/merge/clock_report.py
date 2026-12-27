"""Document-matched effects for a common wall clock, event clock and launch intervention."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from .build import RESULTS
from .clock_checks import read,quality
from .clock_design import ARMS,CALLS,SETTINGS,SHAPES,N,ROUNDS,BLOCKS,PRE,FOLDER
from .clock_inputs import cells
from .design import read as csv_rows
from .graph_report import by
from .stats import lower_rank,write_csv

METRICS={c+"_"+v:("free" if v!="lead" else v,c,"event" if v=="lead" else v)
         for v in ("wall","event","lead") for c in CALLS}
METRICS["eager_submit"]=("free","eager","submit")
INTERACTIONS={"between_"+k:("eager_"+k,"graph_"+k) for k in ("wall","event","lead")}
INTERACTIONS.update({c+"_shift":(c+"_lead",c+"_event") for c in CALLS})
ENDPOINTS=2*2*len(SETTINGS)*len(SHAPES)*(len(METRICS)+len(INTERACTIONS))
M=len(ROUNDS)*N
RANK=lower_rank(M,ENDPOINTS)
PARENTS=ARMS[:2]
assert (ENDPOINTS,M,RANK)==(1152,36,7)


def values(orders):
    """One fully paired contrast per block. Divide within each historical arm."""
    all_values={}
    for m,(prep,entry,k) in METRICS.items():
        all_values[m]={a:orders[prep,entry,a][k] for a in ARMS}
    for m,(x,y) in INTERACTIONS.items():
        all_values[m]={a:all_values[x][a]/all_values[y][a] for a in ARMS}
    return all_values


def reduce(blocks):
    assert len(blocks)==BLOCKS
    trials=[values(b) for b in blocks]
    med=lambda fun:median(fun(b) for b in trials)
    result={}
    for key in (*METRICS,*INTERACTIONS):
        raw={a:med(lambda b:b[key][a]) for a in ARMS}
        raw.update({"vs_"+a:med(lambda b:b[key]["new"]/b[key][a]) for a in PARENTS})
        raw["duplicate"]=med(lambda b:b[key]["aa"]/b[key]["old"])
        result[key]=raw
    return result


def inspect(identity,v,rows):
    p=identity["pr"]
    times=[dict(zip(map(tuple,t["order"]),t["samples"],strict=True)) for t in rows]
    checks=[sample for t in times for sample in t.values()]
    n_ok=sum(q["exact"] for q in checks)
    pending={c+"_"+a:sum(y["lead",c,a]["pending"] for y in times) for c in CALLS for a in ARMS}
    local=[s[t] for s in v["local"] for t in ("pair","old","new")]
    both=dict(**identity,valid=int(quality(p,v) and n_ok==len(checks)),n_samples=len(checks),
              verified=n_ok,local_max=max((s["rel_l2"] for s in local if s["finite"]),default=None),
              local_checks=len(local),dynamic=int(v["dynamic"]["exact"]),duplicate=int(v["duplicate"]["exact"]),
              strict=int(v["pair"]["strict"]),exact=int(v["pair"]["exact"]),l2=v["pair"]["rel_l2"],
              same=v["same_top1"],predictions=v["predictions"],blocks=len(rows),**pending)
    return both,[dict(**identity,metric=k,**u) for k,u in reduce(times).items()]


def label(lo,hi,ok,eps=.01):
    if not ok:
        return "invalid"
    if lo>1+eps:
        return "loss"
    if hi<1-eps:
        return "gain"
    if lo>1-eps and hi<1+eps:
        return "within"
    return "open"


def sign(rows,rank=RANK):
    assert len(rows)==M
    bounds=[]
    for a in PARENTS:
        key="vs_"+a
        x=sorted(z[key] for z in rows)
        q=[median(z[key] for z in rows if z["run"]==j) for j in ROUNDS]
        bounds.extend([x[rank-1],x[-rank],*q])
    return min(bounds),max(bounds)


def drift(rows):
    return max(abs(median(z["duplicate"] for z in rows if z["run"]==j)-1) for j in ROUNDS)


def effects(identity,group,valid,top1):
    assert all(len(group[k,])==M for k in (*METRICS,*INTERACTIONS))
    dd={k:drift(v) for (k,),v in group.items()}
    output={}
    for (k,),values in group.items():
        lo,hi=sign(values)
        d=max(dd[j] for j in INTERACTIONS.get(k,(k,)))
        regular=valid and d<(.03 if k=="eager_submit" else .01)
        alt=valid and d<(.03 if k=="eager_submit" else .02)
        outcome=dict(**identity,metric=k,unit="ratio" if k in INTERACTIONS else "us",n=len(values),
                     rank=RANK,valid=int(valid),max_aa=d,lo=lo,hi=hi,status=label(lo,hi,regular),
                     margin2=label(lo,hi,regular,.02),margin5=label(lo,hi,regular,.05),
                     relaxed=label(lo,hi,alt),matched=label(lo,hi,top1 and regular))
        outcome.update({key:median(x[key] for x in values) for key in ("old","aa","new","vs_old","vs_aa")})
        for j in ROUNDS:
            for col in ("vs_old","vs_aa","duplicate"):
                outcome[f"{col}{j}"]=median(t[col] for t in values if t["run"]==j)
        output[k]=outcome
    return output


def status(x,y):
    if "invalid" in (x,y):
        return "invalid"
    if x=="loss" and y=="gain":
        return "loss_gain"
    if x=="gain" and y=="loss":
        return "gain_loss"
    if x=="gain" and y=="within":
        return "gain_within"
    if x=="loss" and y=="within":
        return "loss_within"
    if "open" in (x,y):
        return "open"
    if x==y:
        return "same_"+x
    return x+"_"+y


def outcome(identity,checks,metrics,historical):
    def total(k):
        return sum(v[k] for v in checks)
    y=dict(**identity,n=len(checks),valid=total("valid"),exact=total("exact"),strict=total("strict"),
           predictions=total("predictions"),same=total("same"),dynamic=total("dynamic"),
           forwards=total("n_samples"),verified=total("verified"),blocks=total("blocks"),
           max_l2=max((v["l2"] for v in checks if v["l2"] is not None),default=None),
           previous_graph=historical["graph_material"],previous_eager=historical["material"])
    y["prior_reversal"]=int(y["previous_graph"]=="1" and y["previous_eager"]=="-1")
    for c in CALLS:
        for a in ARMS:
            y[c+"_"+a]=total(c+"_"+a)
        y[c+"_ready"]=int(all(y[c+"_"+a]==y["blocks"] for a in ARMS))
    for f in ("status","margin2","margin5","relaxed","matched"):
        suffix="" if f=="status" else "_"+f
        for k in ("wall","event","lead"):
            y[k+suffix]=status(*[metrics[a+"_"+k][f] for a in ("graph","eager")])
        for c in CALLS:
            y[c+"_before_after"+suffix]=status(*[metrics[c+"_"+k][f] for k in ("event","lead")])
    return y


def main(dest,root=RESULTS,pre=PRE):
    folder=root/FOLDER.name
    prior={(int(t["pr"]),t["model"],max(int(t["batch"]),int(t["size"]))):t for t in
           csv_rows(dest/"bnb/nf4_eager.csv")}
    assert len(prior)==len(SETTINGS)*len(SHAPES)
    docs=[v for r in (*ROUNDS,3) for v in cells(r)]
    assert len({v["doc"] for v in docs})==len(set(v["sha256"] for v in docs))==M+1
    identity,stats,summaries,outcomes=[],[],[],[]
    for p,m in SETTINGS:
        assert all(quality(p,v) and all(a["exact"] for b in rows for a in b["samples"])
                   for v,rows in read(pre,p,m,3,root).values())
        groups={r:read(folder,p,m,r,root) for r in ROUNDS}
        for h in SHAPES:
            spec=dict(pr=p,model=m,shape=h)
            checks,docs=[],[]
            for r in ROUNDS:
                for j,a in enumerate(cells(r)):
                    v,rows=groups[r][h,j]
                    c,y=inspect(dict(**spec,run=r,request=j,doc=a["doc"]),v,rows)
                    checks.append(c)
                    docs.extend(y)
            valid=all(t["valid"] for t in checks)
            same=all(t["same"]==t["predictions"] for t in checks)
            result=effects(spec,by(docs,("metric",)),valid,same)
            summaries.extend(result.values())
            identity.extend(checks)
            stats.extend(docs)
            outcomes.append(outcome(spec,checks,result,prior[p,m,h]))
    assert len(identity)==864 and len(set(v["doc"] for v in identity))==36
    assert len(stats)==10368 and len(summaries)==288 and len(outcomes)==24
    assert sum(v["prior_reversal"] for v in outcomes)==8
    for name,rows in (("validation",identity),("requests",stats),("effects",summaries),("matched",outcomes)):
        write_csv(dest/f"clock_{name}.csv",rows)
    print("Forward settings",Counter((t["pr"],t["wall"]) for t in outcomes))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--dest",type=Path,default=RESULTS/"tables")
    main(cli.parse_args().dest)
