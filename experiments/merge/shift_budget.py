"""Exact site-subset distributions for a fixed number of Swin tests."""
from collections import Counter
from math import comb,fsum,prod
from itertools import product
from statistics import mean
from .design import read
from .graph_report import by,ROOT
from .stats import write_csv
from .shift_design import FULL,PHASES,MODELS,sites


def mass(items,k):
    """Unordered subsets without replacement, preserving duplicate site values."""
    assert 0<k<=len(items)
    m=[Counter({0:1})]+[Counter() for _ in range(k)]
    for i,v in enumerate(items):
        for j in range(min(i+1,k),0,-1):
            for a,b in m[j-1].items():
                m[j][a+v]+=b
    assert m[k].total()==comb(len(items),k)
    return m[k]


def cross(a,b):
    out=Counter()
    for x,y in a.items():
        for p,q in b.items():
            out[x+p]+=y*q
    return out


def joint(groups,kind,large):
    """Each element carries a signed delta, work, site number and mask flag."""
    dist=Counter({0:1})
    probes=[]
    work=0.
    universe=[site for g in groups for site in g]
    def size(g):
        return len({t["mask"] for t in g}) if large else 1
    tests=sum(map(size,groups))
    if kind=="global":
        # Weight of n/k may be fractional. Keep its denominator explicit.
        n=len(universe)
        return tests,"",sum(t["work"] for t in universe)*tests/n,\
            mass([n*t["delta"] for t in universe],tests),tests
    for g in groups:
        n=len(g)
        k=size(g)
        assert n%k==0
        if kind=="shape":
            dist=cross(dist,mass([t["delta"]*(n//k) for t in g],k))
            work+=sum(t["work"] for t in g)*k/n
            continue
        if kind=="role":
            assert large
            v=by(g,("mask",))
            assert {len(y) for y in v.values()}=={n//k}
            chosen=[y[0] for y in v.values()]
            assert chosen==g[:k]
        elif kind=="first":
            chosen=g[:k]
        elif kind=="last":
            chosen=g[-k:]
        else:
            assert kind=="ends" and large
            chosen=[g[0],g[-1]] if k==2 else g[:1]
        for t in chosen:
            probes.append(str(t["site"]))
            work+=t["work"]
        dist=cross(dist,{sum(t["delta"] for t in chosen)*(n//k):1})
    assert len(probes)==(0 if kind=="shape" else tests)
    return tests," ".join(probes),work,dist,1


def point(target,dist,divisor):
    scale=100/float(target["old_us"])
    actual=float(target["delta"])*scale
    total=dist.total()
    weight=scale/(1_000_000*divisor)
    predicted=fsum(v*weight*n for v,n in dist.items())/total
    error=fsum(abs(v*weight-actual)*n for v,n in dist.items())/total
    pos=sum(n for v,n in dist.items() if v*weight>1)
    return dict(draws=total,levels=len(dist),actual_pp=actual,mean_pp=predicted,
                mae=error,alerts=pos,alarm=pos/total)


def examples(root=ROOT):
    target={(int(q["pr"]),q["model"]):q for q in read(root/"shift_full_effects.csv")
            if q["arm"]=="new" and q["penalty"]=="100"}
    raw={(int(q["pr"]),int(q["site"]),q["phase"]):q for q in read(root/"shift_runs.csv")
         if q["run"]=="0" and q["dtype"]=="f16" and q["penalty"]==q["native"] and int(q["pr"]) in FULL}
    prior={(int(q["pr"]),q["model"],q["phase"],q["method"]):q for q in read(root/"shift_full_predictions.csv")
           if q["arm"]=="new" and q["penalty"]=="100"}
    assert len(target)==16 and len(raw)==576 and len(prior)==96
    for p,m,phase in product(FULL,MODELS,PHASES):
        t=target[p,m]
        ordered=[]
        for z in sites(m):
            a=raw[p,z["site"],phase]
            assert int(a["valid"]) and a["model"]==m
            diff=float(a["delta"])
            integer=round(diff*1e6)
            assert abs(integer/1e6-diff)<1e-10
            ordered.append(dict(site=z["site"],mask=z["role"]=="shift",m=z["m"],n=z["n"],
                delta=integer,work=float(a["old_us"])+float(a["new_us"])))
        groups=list(by(ordered,("m","n")).values())
        for large in (False,True):
            methods=["first","last","shape","global"]+(["role","ends"] if large else [])
            for kind in methods:
                k,ids,work,dist,den=joint(groups,kind,large)
                score=point(t,dist,den)
                if (not large and kind=="first") or kind=="role":
                    q=prior[p,m,phase,kind]
                    assert abs(float(q["predicted_pp"])-score["mean_pp"])<1e-10
                    assert abs(float(q["actual_pp"])-score["actual_pp"])<1e-10
                    assert k==int(q["tested"])
                yield dict(pr=p,model=m,phase=phase,budget="mixed" if large else "single",
                           method=kind,selected=ids,tests=k,sites=len(ordered),work_us=work,
                           label=t["label"],eligible=int(t["label"] not in ("invalid","unstable")),**score)


def totals(cases):
    for (p,phase,budget,method),g in sorted(by(cases,("pr","phase","budget","method")).items()):
        assert len(g)==8
        usable=[t for t in g if t["eligible"]]
        pos=[t for t in usable if t["label"]=="loss"]
        neg=[t for t in usable if t["label"] in ("bounded","gain")]
        unk=[t for t in usable if t["label"]=="unresolved"]
        assert len(usable)==len(pos)+len(neg)+len(unk)
        tests=sum(t["tests"] for t in g)
        assert tests==(53 if budget=="mixed" else 32)
        yield dict(pr=p,phase=phase,budget=budget,method=method,n=len(g),valid=len(usable),
                   tests=tests,work_us=sum(t["work_us"] for t in g),
                   mae=mean(t["mae"] for t in usable),positives=len(pos),negatives=len(neg),
                   unresolved=len(unk),hits=sum(t["alarm"] for t in pos),
                   false=sum(t["alarm"] for t in neg),open=sum(t["alarm"] for t in unk))


def main(root=ROOT):
    data=list(examples(root))
    assert len(data)==320
    summary=list(totals(data))
    assert len(summary)==40
    for key,items in (("examples",data),("totals",summary)):
        write_csv(root/f"shift_budget_{key}.csv",items)


if __name__=="__main__":
    main()
