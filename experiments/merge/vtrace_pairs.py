"""Within-block ratios of historical effects on an actual activation and its control."""
from collections import Counter,defaultdict
from statistics import median,mean

from .graph_report import by
from .stats import lower_rank,median_indices,write_csv

KEY=("pr","op","model","site","dtype","batch","m","n")
TARGETS=("old","new","change")
NAMES=("old","aa","new","change","alternate")
PHASES=("cold","repeat")
MS=(5,10,20)
RANK=lower_rank(31,2496*2*5*2*2)
assert RANK==3
sorted_indices=sorted(median_indices(31))
assert [sorted_indices[j] for j in (249,250,9749,9750)]==[10,10,20,20]


def divide(top,bottom):
    return [a/b for a,b in zip(top,bottom,strict=True)]


def stable(v):
    return (1/1.05<=median(divide(v["aa"],v["old"]))<=1.05 or
            abs(median(x-y for x,y in zip(v["aa"],v["old"],strict=True)))<2)


def factors(real,control):
    # Compute contrasts from integer units of the logged precision. Two
    # floating divisions can place exact equality just inside a bound.
    def ticks(z):
        pairs=[(round(v*1_000_000),v) for v in z]
        assert all(u>0 and u/1_000_000==v for u,v in pairs)
        return [u for u,v in pairs]
    real,control=({k:ticks(x[k]) for k in ("old","new","aa")} for x in (real,control))
    q={k:divide(real[k],control[k]) for k in ("old","new","aa")}
    for key,ref in (("change","old"),("alternate","aa")):
        q[key]=[(a*b)/(c*d) for a,b,c,d in
                zip(real["new"],control[ref],control["new"],real[ref],strict=True)]
    for name,x in q.items():
        z=sorted(x)
        assert len(z)==31 and z[0]>0
        yield name,dict(ratio=z[15],lo=z[10],hi=z[-11],lower=z[RANK-1],upper=z[-RANK])


def samples(trials):
    lookup=defaultdict(dict)
    for t,q in trials:
        if t["example"]:
            k=tuple(t[x] for x in (*KEY,"run"))
            assert t["input"] not in lookup[k]
            lookup[k][t["input"]]=(t,q)
    for key,arms in sorted(lookup.items()):
        old,z=arms["control"]
        new,x=arms["real"]
        common=dict(zip((*KEY,"run"),key,strict=True))
        valid=old["status"]==new["status"]=="ready"
        if valid:
            assert old["parameters"]==new["parameters"] and old["x"]!=new["x"]
            assert all(old[f+"_launch"]==new[f+"_launch"] for f in ("old","new"))
        for p in PHASES:
            row=dict(**common,phase=p,valid=int(valid),actual=new["status"],control=old["status"])
            if valid:
                row.update(stable=int(stable(x[p]) and stable(z[p])))
                for name,d in factors(x[p],z[p]):
                    row.update({name+"_"+k:v for k,v in d.items()})
            yield row


def state(valid,ok,lo,hi,margin):
    if not valid:
        return "invalid"
    if not ok:
        return "unstable"
    v=1+margin/100
    if lo>v:
        return "higher"
    if hi<1/v:
        return "lower"
    return "bounded" if 1/v<lo and hi<v else "unresolved"


def estimate(rows,key):
    refs={"old":("old","aa"),"new":("new",),"change":("change","alternate")}[key]
    r={t["run"]:t for t in rows}
    assert sorted(r)==[0,1,2] and len(rows)==3
    valid=all(t["valid"] for t in rows)
    stable=valid and all(r[i]["stable"] for i in (1,2))
    output=dict(target=key,valid=int(valid),stable=int(stable))
    if valid:
        point=mean(r[i][key+"_ratio"] for i in (1,2))
        output.update(ratio=point,ratio0=r[0][key+"_ratio"])
        for a in ("lo","hi","lower","upper"):
            fn=min if a in ("lo","lower") else max
            output[a]=fn(r[i][name+"_"+a] for i in (1,2) for name in refs)
    for m in MS:
        for frame,a,b in (("label","lo","hi"),("strict","lower","upper")):
            output[frame+str(m)]=state(valid,stable,output.get(a),output.get(b),m)
        assert output["strict"+str(m)] in ("unresolved",output["label"+str(m)])
    return output


def results(records):
    for key,obs in sorted(by(records,(*KEY,"phase")).items()):
        for t in TARGETS:
            yield dict(**dict(zip((*KEY,"phase"),key)),**estimate(obs,t))


def summary(items):
    for (phase,target),group in sorted(by(items,("phase","target")).items()):
        for typ in ("all","layer","softmax"):
            for batch in (0,1,16):
                q=[t for t in group if (not batch or t["batch"]==batch) and (typ=="all" or t["op"]==typ)]
                for m in MS:
                    for k in ("label","strict"):
                        field=k+str(m)
                        hist=Counter(t[field] for t in q)
                        p={t["pr"] for t in q if t[field] in ("higher","lower")}
                        z=[t["ratio"] for t in q if t["stable"]]
                        yield dict(phase=phase,target=target,op=typ,batch=batch,margin=m,method=k,n=len(q),
                                   prs=len({t["pr"] for t in q}),shifted=len(p),ids="|".join(map(str,sorted(p))),
                                   median=median(z) if z else None,
                                   **{v:hist[v] for v in ("higher","lower","bounded","unresolved","invalid","unstable")})


def publish(records,matched,dest):
    assert len(records)==2496*2*3
    items=list(results(records))
    assert len(items)==2496*2*3
    reference={(t["pr"],t["phase"],t["dtype"],t["site"],int(t["test"][5:])):t["valid"]
               for t in matched if t["test"].startswith("input")}
    assert len(reference)==4992
    for t in items:
        flag=reference[t["pr"],t["phase"],t["dtype"],t["site"],t["batch"]]
        assert t["stable"]==flag
    for suffix,q in dict(inputs=records,estimates=items,summary=list(summary(items))).items():
        write_csv(dest/f"vtrace_pair_{suffix}.csv",q)
