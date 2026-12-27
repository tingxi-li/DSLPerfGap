"""Matched effects when the sorted TopK and all addresses are held fixed."""
from collections import Counter
from itertools import combinations
from statistics import mean,median

from .build import RESULTS
from .graph_report import ROOT,by
from .stats import lower_rank,median_indices,write_csv
from .tail_order_check import batch
from .tail_order_design import ARMS,ORDERS,PREP,cases

# 8 comparisons of historical versions and 15 matched comparisons of orders.
TESTS=572*2*2*2*23
RANK=lower_rank(31,TESTS)
assert RANK==3
ranks=sorted(median_indices(31))
assert [ranks[i] for i in (249,250,9749,9750)]==[10,10,20,20]


def compare(base,new):
    assert len(base)==len(new)==31 and min(base+new)>0
    rel=[b/a for a,b in zip(base,new,strict=True)]
    z=sorted(rel)
    d=sorted(b-a for a,b in zip(base,new,strict=True))
    return rel,dict(ratio=z[15],lo=z[10],hi=z[-11],lower=z[RANK-1],upper=z[-RANK],
                    delta=d[15],delta_lo=d[10],delta_hi=d[-11],
                    old_us=median(base),new_us=median(new))


def events(t,phase,samples):
    identity=dict(index=t["index"],run=t["run"],phase=phase)
    changes={}
    status={}
    for key in ORDERS:
        old,aa,new=(samples[key+"_"+a] for a in ARMS)
        _,check=compare(old,aa)
        ok=(1/1.05<=check["ratio"]<=1.05 or abs(check["delta"])<2)
        status[key]=ok
        for ref,base in (("old",old),("aa",aa)):
            changes[key,ref],stats=compare(base,new)
            yield dict(**identity,order=key,test="version",ref=ref,stable=int(ok),**stats)
    for key in ORDERS[1:]:
        yes=int(status[key] and status["rise"])
        for a in ARMS:
            _,stats=compare(samples[key+"_"+a],samples["rise_"+a])
            yield dict(**identity,order=key,test="absolute",ref=a,stable=yes,**stats)
        for a in ("old","aa"):
            _,stats=compare(changes[key,a],changes["rise",a])
            # Within-order ratios as input. Here the difference is dimensionless.
            yield dict(**identity,order=key,test="relative",ref=a,stable=yes,**stats)


def label(test,ok,lo,hi):
    if not ok:
        return "unstable"
    if test=="version":
        return "loss" if lo>1.2 else "gain" if hi<1/1.1 else "other"
    if lo>1.10:
        return "higher"
    if hi<1/1.10:
        return "lower"
    if 1/1.10<lo and hi<1.10:
        return "bounded"
    return "unresolved"


def classify(seq,mode,ref="old"):
    x={(t["run"],t["ref"]):t for t in seq}
    refs=(ref,"aa") if ref=="old" else (ref,)
    assert len(x)==len(seq)==3*len(refs)
    verify=[x[r,j] for r in (1,2) for j in refs]
    main=[x[r,ref] for r in (1,2)]
    good=all(t["stable"] for t in verify)
    point={k:mean(t[k] for t in main) for k in ("ratio","delta","old_us","new_us")}
    limits={k:(min if k in ("lo","lower","delta_lo") else max)(t[k] for t in verify)
            for k in ("lo","hi","lower","upper","delta_lo","delta_hi")}
    outcome=label(mode,good,limits["lo"],limits["hi"])
    strict=label(mode,good,limits["lower"],limits["upper"])
    assert strict in ("other","unresolved") or strict==outcome
    return dict(**point,**limits,ratio0=x[0,ref]["ratio"],ratio1=x[1,ref]["ratio"],ratio2=x[2,ref]["ratio"],
                label=outcome,strict=strict,stable=int(good))


def summarize(checks,allruns):
    groups=by(checks,("index",))
    times=by(allruns,("index","phase"))
    for c in cases():
        i=c["index"]
        samples=groups[i,]
        assert [x["run"] for x in samples]==[0,1,2]
        assert len({s["expected"] for s in samples})==3 or c["k"]<5
        valid=int(all(t["valid"] for t in samples))
        for phase in PREP:
            base=dict(**c,phase=phase,valid=valid)
            if not valid:
                yield base,[],[]
                continue
            assert len({s["parent"] for s in samples})==len({s["merge"] for s in samples})==1
            base.update({k:samples[0][k] for k in ("parent","merge","same","nodes","old_nodes")})
            rows=times[i,phase]
            assert len(rows)==69
            vs=[]
            pairs=[]
            def take(v,kind,side=None):
                return [t for t in rows if t["order"]==v and t["test"]==kind and
                        (side is None or (t["ref"]=="new")==bool(side=="new"))]
            for v in ORDERS:
                item=classify(take(v,"version"),"version")
                if c["pr"]==40941:
                    item.update({"insert"+str(t["run"]):t["insert_"+v] for t in samples})
                vs.append(dict(**base,order=v,**item))
            for v in ORDERS[1:]:
                item=classify(take(v,"relative"),"relative")
                for side in ("old","new"):
                    s=classify(take(v,"absolute",side),"absolute",side)
                    item.update({side+"_"+k:value for k,value in s.items()})
                item["left"]=vs[0]["label"]
                item["right"]=next(t["label"] for t in vs if t["order"]==v)
                item["flip"]=int({item["left"],item["right"]}=={"gain","loss"})
                pairs.append(dict(**base,baseline=v,**item))
            yield base,vs,pairs


def effect(base,versions,paired):
    if not base["valid"]:
        return dict(**base)
    item=dict(**base)
    for prefix,key in (("","label"),("strict_","strict")):
        z={t["order"]:t[key] for t in versions}
        pos=[q for q in z if z[q]=="loss"]
        neg=[q for q in z if z[q]=="gain"]
        screen=[q for q in versions if q["ratio0"]>1.20 and q[key]=="loss"]
        item.update({prefix+k:v for k,v in dict(loss=int(bool(pos)),gain=int(bool(neg)),
            flip=int(bool(pos and neg)),nloss=len(pos),ngain=len(neg),located=int(bool(screen)),
            rise_fall=int({z["rise"],z["fall"]}=={"gain","loss"}),
            expected=int(z["rise"]=="gain" and z["fall"]=="loss"),
            mix_hit=int(any(t["order"]=="mix" for t in screen)),risk_orders="|".join(pos),
            fast_orders="|".join(neg)).items()})
    assert all(t["flip"]==int({t["left"],t["right"]}=={"gain","loss"}) for t in paired)
    for t in versions:
        item.update({t["order"]+"_"+key:t[key] for key in
                     ("old_us","new_us","ratio","delta","label","strict","ratio0","stable")})
    item.update({"rf_"+k:paired[0][k] for k in ("ratio","lo","hi","label","strict","old_ratio","new_ratio",
                                             "old_label","new_label","old_strict","new_strict")})
    return item


def totals(rows):
    for key,items in sorted(by(rows,("pr","m","phase")).items()):
        p,m,phase=key
        groups=[("all",items)]
        if m==1:
            groups.append(("common",[t for t in items if t["core"]]))
        groups.extend((str(n),seq) for (n,),seq in sorted(by(items,("n",)).items()))
        for name,q in groups:
            usable=[t for t in q if t["valid"]]
            counts={prefix+k:sum(t[prefix+k] for t in usable) for prefix in ("","strict_")
                    for k in ("loss","gain","flip","rise_fall","expected","located","mix_hit")}
            for val in ("old_","new_",""):
                for typ in ("higher","lower","unresolved","bounded","unstable"):
                    counts[val+typ]=sum(t["rf_"+val+"label"]==typ for t in usable)
            good=[t for t in usable if t["rf_label"]!="unstable"]
            mid={k:median(t["rf_"+k] for t in good) if good else None for k in ("old_ratio","new_ratio","ratio")}
            yield dict(pr=p,m=m,phase=phase,subset=name,cases=len(q),valid=len(usable),stable=len(good),
                       **counts,**mid)


def main(root=RESULTS,dest=ROOT):
    logs=[]
    metrics=[]
    for c,obs in batch(root/"tail_order",False,root):
        logs.append(c)
        for phase,values in obs.items():
            metrics.extend(events(c,phase,values))
    assert len(logs)==572*3
    variants=[]
    effects=[]
    comparisons=[]
    for base,v,p in summarize(logs,metrics):
        variants.extend(v)
        comparisons.extend(p)
        effects.append(effect(base,v,p))
    assert len(effects)==572*2
    for key,x in dict(checks=logs,runs=metrics,variants=variants,order=comparisons,effects=effects,
                      totals=list(totals(effects))).items():
        write_csv(dest/f"tail_order_{key}.csv",x)
    print("attempts",len(logs),"valid",sum(q["valid"] for q in logs),"effects",len(effects),
          "reversals",sum(t.get("flip",0) for t in effects),"simultaneous rank",RANK)


if __name__=="__main__":
    main()
