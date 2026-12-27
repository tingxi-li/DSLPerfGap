"""Matched deployment pairs with the same Gather workload and different batches."""
from collections import Counter
from itertools import product
from statistics import mean,median

from .bias_full_report import classify,MARGINS
from .build import RESULTS
from .design import read
from .graph_report import by,ROOT
from .stats import write_csv

PANELS=("scope","choice")
KNOWN={"bounded","gain","loss"}
METHODS=("first","shape","all")
SCHEDULES=("cold","eight")


def forced(labels):
    losses=sum(x=="loss" for x in labels)
    rest=sum(x in {"bounded","gain"} for x in labels)
    return min(losses,rest)


def reduce_local(items):
    """Return number measured and total paired increment at observed site count."""
    q=sorted(items,key=lambda t:int(t["site"]))
    groups=[int(z["group"]) for z in q]
    assert q and [int(z["site"]) for z in q]==list(range(len(q)))
    assert all(groups[i]==i and i<=j for j,i in enumerate(groups))
    deltas=[float(z["delta0"]) for z in q]
    return dict(first=(1,deltas[0]*len(q)),
                shape=(len(set(groups)),sum(deltas[i] for i in groups)),
                all=(len(q),sum(deltas)))


def paired(a,b):
    """Bound the direct, matched difference over the nine image groups."""
    left={r["request"]:r for r in a}
    right={r["request"]:r for r in b}
    assert len(a)==len(b)==len(left)==len(right)==9 and left.keys()==right.keys()
    for j,t in left.items():
        u=right[j]
        assert len(u["ids"].split("|"))==16 and t["ids"]==u["ids"].split("|")[0]
        assert t["warm"]==u["warm"] and int(t["warm"])>0
    out={}
    for source,target in (("pct","pp"),("delta","us")):
        changes=sorted(float(t[source])-float(right[j][source]) for j,t in left.items())
        for k,i in (("lo",1),("hi",7),("med",4)):
            out[f"{target}_{k}"]=changes[i]
    return out


def combine(runs,requests,key):
    result={}
    m,d,p=key
    prefix=dict(model=m,dtype=d,panel=p)
    for b in ("1","16"):
        def get(a,base,r):
            (v,)=runs[m,d,p,b,a,base,str(r)]
            return v
        ref=[get("new",j,r) for j,r in product(("old","aa"),(1,2))]
        drift=max(abs(float(get("aa","old",r)["pct"])) for r in (1,2))
        lo=min(float(t["lo"]) for t in ref)
        hi=max(float(t["hi"]) for t in ref)
        old=get("aa","old",0)["old_us"]
        assert old==get("new","old",0)["old_us"]
        out=dict(drift=drift,stable=int(drift<1),lo=lo,hi=hi,old0=float(old),
                 observed0=float(get("new","old",0)["pct"]))
        for k in ("pct","old_us","delta"):
            out[k]=mean(float(t[k]) for t in ref[:2])
        for h in MARGINS:
            out[f"label{h}"]=classify(lo,hi,drift<1,h)
        result[b]=out
    blocks=[]
    for j,r in product(("old","aa"),("1","2")):
        u,v=[requests[m,d,p,b,"new",j,r] for b in ("1","16")]
        blocks.append(dict(**prefix,base=j,run=r,**paired(u,v)))
    ok=int(all(t["stable"] for t in result.values()))
    pair=dict(**prefix,stable=ok)
    for b,z in result.items():
        pair.update({f"b{b}_{k}":v for k,v in z.items()})
    for h in MARGINS:
        pair[f"minimum{h}"]=forced([z[f"label{h}"] for z in result.values()])
    for k in ("pp","us"):
        lo=min(t[k+"_lo"] for t in blocks)
        hi=max(t[k+"_hi"] for t in blocks)
        pair[k+"_lo"]=lo
        pair[k+"_hi"]=hi
        pair[k+"_med"]=mean(t[k+"_med"] for t in blocks[:2])
        pair[k+"_direction"]=("unstable" if not ok else "higher" if lo>0 else
                              "lower" if hi<0 else "unresolved")
    return pair,blocks,result


def forecasts(pair,points,cases):
    m,d,p=[pair[x] for x in ("model","dtype","panel")]
    totals={(phase,method):record for phase in SCHEDULES
            for method,record in reduce_local(cases[m,d,phase]).items()}
    for b,t in points.items():
        key=dict(model=m,dtype=d,panel=p,batch=b,actual=t["pct"],stable=t["stable"],
                 **{f"label{h}":t[f"label{h}"] for h in MARGINS})

        def trial(method,phase,denom,sites,value):
            return dict(**key,method=method,phase=phase,denom=denom,sites=sites,
                        prediction=value,error=value-t["pct"])
        yield trial("zero","none","none",0,0.)
        yield trial("observed","none","paired",0,t["observed0"])
        for (phase,method),(k,amount) in totals.items():
            for basis,price in (("fixed",points["1"]["old0"]),("batch",t["old0"])):
                yield trial(method,phase,basis,k,100*amount/price)


def evaluate(rows,margin):
    key=f"label{margin}"
    alerts=[t for t in rows if t["prediction"]>margin]
    hit=sum(t[key]=="loss" for t in alerts)
    false=sum(t[key] in {"bounded","gain"} for t in alerts)
    harm=sum(t[key]=="loss" for t in rows)
    defined=sum(t[key] in KNOWN for t in rows)
    estimate=[abs(t["error"]) for t in rows if t["stable"]]
    return dict(n=len(rows),determinate=defined,harm=harm,alerts=len(alerts),
                hit=hit,miss=harm-hit,false=false,unresolved=len(alerts)-hit-false,
                errors=harm-hit+false,stable=len(estimate),mae=mean(estimate),
                tests=sum(t["sites"] for t in rows if t["batch"]=="1"))


def summary(forecast,pairs):
    dims=("panel","phase","method","denom")
    for key,values in sorted(by(forecast,dims).items()):
        assert len(values)==56
        panel,phase,method,basis=key
        blind=basis in ("none","fixed")
        if blind:
            assert all(len(z)==2 and z[0]["prediction"]==z[1]["prediction"]
                       for z in by(values,("model","dtype")).values())
        for h in MARGINS:
            minimum=sum(u[f"minimum{h}"] for u in pairs if u["panel"]==panel)
            line=evaluate(values,h)
            if blind:
                assert line["errors"]>=minimum
            yield dict(**dict(zip(dims,key)),margin=h,minimum=minimum,blind=int(blind),**line)


def main(root=RESULTS,dest=ROOT):
    idx=("model","dtype","panel","batch","arm","base","run")
    def group(table):
        return by([t for t in read(dest/f"bias_full_{table}.csv") if t["cache"]=="0"
                   and t["arm"] in ("aa","new")],idx)
    cases=by([t for t in read(dest/"bias_local_cases.csv") if t["arm"]=="new" and t["cache"]=="0"],
             ("model","dtype","phase"))
    runs,requests=group("runs"),group("requests")
    forecast,pairs,contrasts=[],[],[]
    for key in sorted({t[:3] for t in runs}):
        pair,blocks,points=combine(runs,requests,key)
        pairs.append(pair)
        contrasts.extend(blocks)
        forecast.extend(forecasts(pair,points,cases))
    assert Counter(t["panel"] for t in pairs)=={p:28 for p in PANELS}
    assert len(forecast)==56*2*14 and len(contrasts)==56*4
    for name,data in dict(pairs=pairs,contrasts=contrasts,forecasts=forecast,
                          policy=list(summary(forecast,pairs))).items():
        write_csv(dest/f"bias_batch_{name}.csv",data)
    print("matched",len(pairs),"model and precision pairs across both panels")


if __name__=="__main__":
    main()
