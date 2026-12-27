"""Placement versus count, matched in a full-model timing block. See POSITION.md."""
from collections import Counter
from math import ceil,isclose
from statistics import median

import numpy as np

from .build import RESULTS
from .graph_report import (COUNTS, N, ROOT, STUDIES, by, cluster, confirm,
                           describe_cell, extract, process)
from .stats import data, write_csv

PANELS=("sites","lm_scope","attention_scope","kv_history","awq")
BASELINES=("old","aa")
STATES=("positive","negative","inside","unresolved","invalid","unstable")


def placement(study,t):
    """Canonical scope -> (measurement name, actual sites)."""
    if study in ("attention_scope","kv_history"):
        n=t["layers"]
        plan=t["plan"]
        wanted={"first":"first1","middle":"middle","last":"last","half":f"first{n//2}",
                "even":"even","all":"new"}
        def which(a):
            entries=plan[a]
            assert len(entries)==n and set(entries)<={"new","old"}
            return tuple(j for j,arm in enumerate(entries) if arm=="new")
    else:
        lm=study=="lm_scope"
        plan=t["plans" if lm else "plan"]
        seq=t["sites" if lm else "order"]
        n=len(seq)
        assert len(set(seq))==n
        wanted={x:x for x in ["first","last","quarter","half","all"]}
        if lm:
            wanted["middle"]="middle"
        def which(a):
            assert all(v=="new" for v in plan[a].values())
            return tuple(sorted(int(j) if lm else seq.index(j) for j in plan[a]))

    assert which("aa")==which("old")==()
    use={key:(arm,which(arm)) for key,arm in wanted.items()}
    assert use["first"][1]==(0,) and use["last"][1]==(n-1,)
    if "middle" in use:
        i,=use["middle"][1]
        assert 0<i<n-1 and i==t.get("middle",n//2)
    if "quarter" in use:
        assert use["quarter"][1]==tuple(range(ceil(n/4)))
    if "even" in use:
        assert use["even"][1]==tuple(range(0,n,2))
        assert len(use["even"][1])==len(use["half"][1])
    assert use["half"][1]==tuple(range(ceil(n/2))) and use["all"][1]==tuple(range(n))
    assert 1<ceil(n/2)<n
    return use


def tests(order):
    yield "placement","first","last"
    if "middle" in order:
        yield "placement","first","middle"
    if "even" in order:
        yield "placement","half","even"
    yield "expand","first","half"
    yield "expand","half","all"
    yield "residual","half","all"


def classify(lo,hi,margin):
    assert lo<=hi and margin>0
    if lo>margin:
        return "positive"
    if hi< -margin:
        return "negative"
    if lo>= -margin and hi<=margin:
        return "inside"
    return "unresolved"


def difference(a,b,base,share=None):
    """Return all matched contrasts, optionally a response minus a scaled response."""
    delta=(b-a) if share is None else ((a-base)-share*(b-base))
    return delta,100*delta/base


def block_estimates(samples,order):
    """Equal dimensions. Fold first, then request, then original block."""
    out={}
    for key,parts in samples.items():
        matrix=np.array(parts,dtype=float)
        assert matrix.shape==(3,N,11) and np.min(matrix)>0 and np.isfinite(matrix).all()
        out[key]=matrix
    x={s:out[name] for s,(name,_) in order.items()}
    return {**x,**{k:out[k] for k in BASELINES}}


def center(raw):
    return np.median(np.median(raw,axis=-1),axis=-1)


def check_status(stats,names,screen=False):
    required=[stats[k] for k in ("aa",*names)]
    if any(not x["valid"] or (screen and not x["valid_screen"]) for x in required):
        return "invalid"
    if not stats["aa"]["stable_aa"] or (screen and abs(stats["aa"]["ratio0"]-1)>=.01):
        return "unstable"
    return ""


def estimates(order,z,stats):
    """Classify raw paired contrasts, holding replacement counts exact."""
    for kind,a,b in tests(order):
        left,right=order[a],order[b]
        k,l=len(left[1]),len(right[1])
        shift=l-k
        assert (kind=="placement")==bool(shift==0)
        status=check_status(stats,(left[0],right[0]))
        effects=[]
        props={}
        for den in BASELINES:
            num,pct=difference(z[a],z[b],z[den],k/l if kind=="residual" else None)
            med=np.median(pct,axis=-1)
            vals=[cluster(v) for v in med[1:]]
            effects.extend(vals)
            props.update({den+str(j+1):x[0] for j,x in enumerate(vals)})
            if den=="old":
                us=float(np.mean(center(num)[1:]))
        lo=min(v[1] for v in effects)
        hi=max(v[2] for v in effects)
        yield dict(kind=kind,start=a,end=b,k=k,l=l,common=len(set(left[1])&set(right[1])),
                   added=shift if kind=="expand" else None,delta_us=us,
                   per_add_us=us/shift if kind=="expand" else None,**props,
                   pp=median([props["old1"],props["old2"]]),lo=lo,hi=hi,
                   material=status or classify(lo,hi,1),half_band=status or classify(lo,hi,.5))


def scaled(z,n,k,role):
    """Fold zero only. Also swap the two A/A graphs for the duplicate test."""
    x=[]
    for den,other in (("old","aa"),("aa","old")):
        candidate=z[other] if role=="aa" else z[role] if role!="zero" else z[den]
        raw=100*(candidate[0]-z[den][0])/z[den][0]
        x.append(float(center(raw))*n/k)
    return x


def predict(order,z,stats):
    full=order["all"][0]
    n=len(order["all"][1])
    target={k:center(100*(z["all"]-z[k])/z[k]) for k in BASELINES}
    actual=median(target["old"][1:])
    assert isclose(actual,100*(stats[full]["ratio"]-1),abs_tol=1e-9)
    for role in ("zero","aa",*order):
        arm,idx=order.get(role,("aa",()))
        k=len(idx) or 1
        y,yalt=scaled(z,n,k,role)
        if role!="zero":
            assert isclose(y,100*(stats[arm]["ratio0"]-1)*n/k,abs_tol=1e-8)
        worst=max(abs(p-out) for p in (y,yalt) for t in target.values() for out in t[1:])
        state=check_status(stats,(arm,full),screen=True)
        err=abs(y-actual)
        assert worst+1e-9>=err
        yield dict(source=role,k=len(idx),forecast=y,forecast_alt=yalt,truth=actual,absolute=err,
                   worst=worst,truth1=target["old"][1],truth2=target["old"][2],
                   difference=y-actual,status=state or "measured")


def read_panel(study,files):
    req,tr,raw=[],[],[]
    for f in files:
        keep=[x for x in data(f) if x.get("phase")=="full" or x["kind"]=="trace"]
        extract(study,keep,req,[],tr)
        raw.extend(x for x in keep if x["kind"]=="time")
    stats=list(confirm(list(process(req,study)),study))
    fields=STUDIES[study]
    curves=by(stats,fields)
    samples=by(raw,fields)
    assert curves.keys()==samples.keys()
    for key,plans in by(tr,fields).items():
        assert sorted(x["run"] for x in plans)==[0,1,2]
        order=placement(study,plans[0])
        assert all(placement(study,q)==order for q in plans[1:])
        times=sorted(samples[key],key=lambda x:(x["run"],x["request"]))
        assert [(x["run"],x["request"]) for x in times]==[(r,q) for r in range(3) for q in range(N)]
        assert all(x["inner"]==1 for x in times)
        z=block_estimates({k:[[v["samples"][k] for v in times[i:i+N]] for i in range(0,3*N,N)]
                           for k in times[0]["samples"]},order)
        lookup={x["arm"]:x for x in curves[key]}
        tag=dict(study=study,**dict(zip(fields,key)),n=len(order["all"][1]))
        yield tag,order,z,lookup


def aggregate(rows):
    for fields,items in by(rows,("study","pr","op","kind","start","end")).items():
        tag=dict(zip(("study","pr","op","kind","start","end"),fields))
        for band in ("material","half_band"):
            counts=Counter(x[band] for x in items)
            assert counts.keys()<=set(STATES)
            keep=[abs(x["pp"]) for x in items if x[band] not in ("invalid","unstable")]
            yield dict(**tag,band=band,n=len(items),**{s:counts[s] for s in STATES},
                       median_abs=median(keep) if keep else None,maximum_abs=max(keep,default=None))


def errors(rows):
    for fields,items in by(rows,("study","pr","op","source")).items():
        tag=dict(zip(("study","pr","op","source"),fields))
        keep=[x for x in items if x["status"]=="measured"]
        costs=[x["absolute"] for x in keep]
        both=[x["worst"] for x in keep]
        yield dict(**tag,n=len(items),eligible=len(keep),
                   invalid=sum(x["status"]=="invalid" for x in items),
                   unstable=sum(x["status"]=="unstable" for x in items),
                   median=median(costs) if costs else None,
                   worst_median=median(both) if both else None,
                   mean=sum(costs)/len(costs) if costs else None,
                   max_abs=max(costs,default=None),
                   within1=sum(c<=1 for c in costs),within1_all=sum(c<=1 for c in both))


def main(root=RESULTS,dest=ROOT):
    rows=[]
    forecasts=[]
    inputs=0
    for s in PANELS:
        files=sorted(p for p in (root/s).glob("*.jsonl.gz") if not p.name.startswith("mixed-"))
        found=0
        for info,plan,z,stats in read_panel(s,files):
            inputs+=1
            found+=1
            rows.extend(dict(**info,**x) for x in estimates(plan,z,stats))
            forecasts.extend(dict(**info,**x) for x in predict(plan,z,stats))
        assert found==COUNTS[s]
    assert inputs==245
    write_csv(dest/"position.csv",rows)
    write_csv(dest/"position_counts.csv",list(aggregate(rows)))
    write_csv(dest/"position_forecasts.csv",forecasts)
    write_csv(dest/"position_error.csv",list(errors(forecasts)))
    print(inputs,"settings",len(rows),"contrasts",len(forecasts),"extrapolations")


if __name__=="__main__":
    main()
