"""Analyze full settings and the legal edges of each crossed experiment."""
from collections import defaultdict
from itertools import combinations
import json
from statistics import median

from .analyze import DEV,THRESH,DEFAULT
from .build import RESULTS
from .cross import grid,schedule
from .cross_design import GRID,PAIR,VALID,flatten,main as validate_design
from .design import read
from .stats import lower_rank,data,write_csv,pair


TESTS=6*len(read(VALID))
K=lower_rank(31,TESTS)
assert K>0


def read_run(root,key,r):
    seed,plan=schedule(key,r)
    raw=data(root/"cross"/f"{key}-{r}.jsonl.gz")
    assert raw[0]["seed"]==seed
    order=[int(x["index"]) for x in plan]
    times=[x for x in raw if x["kind"] in ("time","failed")]
    costs={x["index"]:x for x in raw if x["kind"]=="cost"}
    assert raw[1]["schedule"]==order==[x["index"] for x in times]
    assert sorted(costs)==list(range(len(order)))
    trial={}
    seq=None
    for x,info in zip(times,plan,strict=True):
        idx=x["index"]
        assert x["dataset"]==key and x["run"]==r and x["batch"]=="cross"
        z=dict(dataset=key,index=idx,run=r,order=order.index(idx),valid=0,
               elapsed_s=costs[idx]["elapsed_s"],seed=seed)
        if x["kind"]=="time":
            assert x["seed"]==seed and len(x["checks"])==10
            assert x["valid"]==all(c["passed"] for c in x["checks"])
            a,b=x["samples"]["old"],x["samples"]["new"]
            assert len(a)==len(b)==len(x["order"])==31
            if seq is None:
                seq=x["order"]
            assert x["order"]==seq and all(sorted(row)==["new","old"] for row in seq)
            ratios=sorted(v/u for u,v in zip(a,b,strict=True))
            z.update(valid=int(x["valid"]),**pair(a,b),low=ratios[K-1],high=ratios[-K])
        else:
            z["error"]=str(x.get("errors") or x.get("error"))[-200:]
        trial[idx]=z
    return trial


def label(held,adjust=False):
    if not all(x["valid"] for x in held):
        return "invalid"
    low,high=("low","high") if adjust else ("lo","hi")
    if all(x[high]<=1/DEV for x in held):
        return "gain"
    if all(x[low]>THRESH for x in held):
        return "loss"
    return "unresolved"


def summarize(info,trial):
    out=dict(**info,valid=int(all(x["valid"] for x in trial)),
             status=label(trial),adjusted=label(trial,True),elapsed_s=sum(x["elapsed_s"] for x in trial))
    assert out["adjusted"]=="unresolved" or out["adjusted"]==out["status"]
    if out["valid"]:
        for k,x in enumerate(trial):
            out.update({name+str(k):x[name] for name in ("old_us","new_us","ratio","delta","lo","hi","low","high")})
        out.update(ratio=median(x["ratio"] for x in trial),delta=median(x["delta"] for x in trial))
    return out


def edge(a,b):
    sa,sb=a["mask"],b["mask"]
    fields=a["factors"].split()
    assert fields==b["factors"].split() and len(sa)==len(sb)==len(fields)
    if sum(u!=v for u,v in zip(sa,sb))!=1:
        return None
    key,=[k for k,u,v in zip(fields,sa,sb,strict=True) if u!=v]
    x,y=flatten(json.loads(a["params"])),flatten(json.loads(b["params"]))
    assert sorted(k for k in x if x[k]!=y[k])==[key]
    def flip(k):
        return {a[k],b[k]}=={"loss","gain"}
    out=dict(field=key,scalar=int(key!="kv_vector"),x=json.dumps(x[key]),y=json.dumps(y[key]),
             a=a["index"],b=b["index"],left=sa,right=sb,from_loss=int("1" not in sa),
             to_gain=int("0" not in sb),a_status=a["status"],b_status=b["status"],
             invert=int(flip("status")),strict=int(flip("adjusted")))
    if a["valid"] and b["valid"]:
        out.update(a_ratio=a["ratio"],b_ratio=b["ratio"],
                   relative=median(b[f"ratio{r}"]/a[f"ratio{r}"] for r in range(3)),
                   rel_low=min(b[f"low{r}"]/a[f"high{r}"] for r in range(3)),
                   rel_high=max(b[f"high{r}"]/a[f"low{r}"] for r in range(3)))
    return out


def outcomes(values,edges,adjust=False):
    label_key,cut=("adjusted","strict") if adjust else ("status","invert")
    fail,ref=values[0],values[-1]
    assert fail["distance"]==0 and "0" not in ref["mask"] and fail["gain"]==ref["gain"]
    replicated=fail[label_key]=="loss" and ref[label_key]=="gain"
    swaps=[e for e in edges if e[cut]]
    scalar=[e for e in swaps if e["scalar"]]
    rescued=[e for e in scalar if e["from_loss"] and fail[label_key]=="loss"]
    def show(xs):
        return " ".join(sorted(set(x["field"] for x in xs)))
    gains=[x for x in values if x[label_key]=="gain"]
    d=min((x["distance"] for x in gains),default=None) if fail[label_key]=="loss" else None
    return dict(loss_state=fail[label_key],gain_state=ref[label_key],
                replicated=int(replicated),edges=len(edges),flips=len(swaps),scalar_flips=len(scalar),
                factors=show(swaps),scalar=show(scalar),restoring=show(rescued),
                any_scalar=int(replicated and bool(scalar)),restored=int(replicated and bool(rescued)),
                minimum=d,minimal=" / ".join(x["changed"] for x in gains if x["distance"]==d))


def results(key,cells,p,corners):
    common=dict(dataset=key,study=p["study"],pr=p["pr"],id=p["id"],loss=int(p["loss"]),gain=int(p["gain"]))
    values=[]
    for item in corners:
        if item["exclusion"]:
            continue
        r=cells[int(item["index"])]
        assert r["params"]==item["params"]
        values.append({**item,**r,"distance":int(item["distance"])})
    assert len(corners)==2**len(values[0]["mask"])
    assert values[0]["original"]==p["loss"] and values[-1]["original"]==p["gain"]
    edges=[]
    for a,b in combinations(values,2):
        e=edge(a,b)
        if e:
            edges.append({**common,**e})
    result=dict(**common,eligible=len(values),excluded=len(corners)-len(values),
                valid=sum(x["valid"] for x in values),n_factors=len(values[0]["mask"]),
                loss_index=values[0]["index"],gain_index=values[-1]["index"],
                loss_ratio=values[0].get("ratio"),gain_ratio=values[-1].get("ratio"),
                **outcomes(values,edges),
                **{"adjusted_"+k:v for k,v in outcomes(values,edges,True).items()})
    return edges,result


def main(root=RESULTS,dest=DEFAULT):
    validate_design()
    pairs=read(PAIR)
    design=read(GRID)
    timings,contrasts,entries,analysis=[],[],[],[]
    for key,items in grid().items():
        runs=[read_run(root,key,r) for r in range(3)]
        cells={}
        for j,info in enumerate(items):
            trial=[x[j] for x in runs]
            timings.extend(trial)
            cells[j]=summarize(info,trial)
            entries.append(cells[j])
        for p in pairs:
            if key!=p["study"]+"_"+p["id"]:
                continue
            corner=[z for z in design if z["dataset"]==key and z["loss"]==p["loss"]]
            edges,r=results(key,cells,p,corner)
            contrasts.extend(edges)
            analysis.append(r)
            print(key,r["loss"],"to",r["gain"],r["replicated"],r["scalar"],r["minimum"],r["minimal"])
    assert len(timings)==len(entries)*3==390 and len(pairs)==len(analysis)
    sums=[]
    for scope in ("cohort","history","native"):
        for mode in ("","adjusted_"):
            samples=[x for x in analysis if x["study"]==scope]
            hits=[x for x in samples if x[mode+"replicated"]]
            def subset(k):
                return [x for x in hits if x[mode+k]]
            sums.append(dict(study=scope,policy=mode.strip("_") or "pointwise",pairs=len(samples),
                             prs=len(set(x["pr"] for x in samples)),replicated=len(hits),
                             tested_whole=sum(x["valid"]==x["eligible"] and x["excluded"]==0 for x in samples),
                             replicated_pr=len(set(x["pr"] for x in hits)),
                             **{k:len(subset(k)) for k in ("any_scalar","restored")},
                             **{k+"_pr":len(set(x["pr"] for x in subset(k))) for k in ("any_scalar","restored")}))
    for name,rows in (("times",timings),("cells",entries),("edges",contrasts),("pairs",analysis),("summary",sums)):
        write_csv(dest/f"cross_{name}.csv",rows)
    print("order statistic",K,"invalid",sum(not x["valid"] for x in entries))
    for s in sums:
        print(s)


if __name__=="__main__":
    main()
