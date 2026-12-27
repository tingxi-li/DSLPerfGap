"""Changes at fixed Swin operands and the counterfactual mask-value sweep."""
from collections import Counter
from itertools import product
from statistics import mean
from math import prod

from .build import RESULTS
from .framework_check import validate_manifest
from .graph_report import by,ROOT
from .shift_check import job
from .shift_design import MODELS,PHASES,ARMS,CHANGES,TYPES,sites,levels
from .stats import lower_rank,write_csv
from .vtrace_report import pair31,label

GROUP=("pr","model","site","role","native","dtype","m","n","phase")
FACTORS=98*4*2*3*3*2*2*2*2
K=lower_rank(31,FACTORS)
assert K==3


def divide(x,y):
    return [a/b for a,b in zip(x,y,strict=True)]


def stats(q):
    x=sorted(q)
    assert len(x)==31 and x[0]>0
    return dict(ratio=x[15],lo=x[10],hi=x[20],lower=x[K-1],upper=x[-K])


def diff(ready,stable,lo,hi):
    if not ready:
        return "invalid"
    if not stable:
        return "unstable"
    if lo>1.10:
        return "larger"
    if hi<1/1.10:
        return "smaller"
    if lo>1/1.10 and hi<1.10:
        return "bounded"
    return "unresolved"


def ticks(samples):
    # The logger rounds each elapsed microsecond measurement to six decimal
    # places. Use that precision for integer cross-products before one division.
    v=[round(t*1000000) for t in samples]
    assert all(i>0 and i/1000000==s for i,s in zip(v,samples,strict=True))
    return v


def compare(xs,ys):
    xs,ys=({k:ticks(v) for k,v in trial.items()} for trial in (xs,ys))
    a,b=xs["new"],ys["new"]
    for base in ("old","aa"):
        u,v=xs[base],ys[base]
        yield "old",base,stats(divide(u,v))
        yield "new",base,stats(divide(a,b))
        change=[(x*y)/(z*w) for x,y,z,w in zip(a,v,u,b,strict=True)]
        yield "change",base,stats(change)


def observation(ts):
    aa=pair31(ts["old"],ts["aa"])
    main=pair31(ts["old"],ts["new"])
    other=pair31(ts["aa"],ts["new"])
    return dict(stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                aa=aa["ratio"],aa_diff=aa["delta"],old_us=main["old_us"],new_us=main["new_us"],
                ratio=main["ratio"],delta=main["delta"],lo=min(main["lo"],other["lo"]),
                hi=max(main["hi"],other["hi"]),floor=min(main["delta_lo"],other["delta_lo"]))


def extract(meta,valid,times,marks,cases,pairs,checks):
    data={k:meta[k] for k in (*GROUP[:-1],"run")}
    for k,z in valid.items():
        rec=dict(meta,penalty=k,valid=int(z["valid"]),**marks[k],
                 **{a+"_y":z["hashes"][a] for a in ARMS})
        for a in ("old","new"):
            for metric in ("mass","relative","distribution"):
                rec[a+"_"+metric]=z["quality"][a]["checks"]["y"][metric]
        checks.append(rec)
    for phase,table in times.items():
        points={}
        for p in valid:
            ready=bool(valid[p]["valid"])
            assert ready==(p in table)
            q=observation(table[p]) if ready else dict(stable=0)
            points[p]=q
            cases.append(dict(**data,phase=phase,penalty=p,valid=int(ready),**q,below=marks[p]["below"],
                zeros=marks[p]["zeros"]))
        if 100 not in valid:
            continue
        for other in (0,64,160):
            cfg=dict(**data,phase=phase,other=other)
            ready=100 in table and other in table
            ok=points[100]["stable"] and points[other]["stable"]
            exact=all(valid[100]["hashes"][a]==valid[other]["hashes"][a] for a in ARMS)
            base=dict(**cfg,valid=int(ready),stable=int(ok),exact=int(exact),
                      gold=int(marks[100]["gold"]==marks[other]["gold"]))
            if ready:
                for target,ref,u in compare(table[100],table[other]):
                    pairs.append(dict(**base,target=target,ref=ref,**u))
            else:
                for target,ref in product(("old","new","change"),("old","aa")):
                    pairs.append(dict(**base,target=target,ref=ref))


def summarize(cases):
    for keys,group in sorted(by(cases,(*GROUP,"penalty")).items()):
        g=sorted(group,key=lambda r:r["run"])
        assert [r["run"] for r in g]==[0,1,2]
        a,b,c=g
        entry=dict(zip((*GROUP,"penalty"),keys))
        ready=all(x["valid"] for x in g)
        stable=all(x["stable"] for x in (b,c))
        alarm=bool(a["valid"] and a["ratio"]>1.2)
        measures={}
        if ready:
            measures.update({k:mean((b[k],c[k])) for k in ("ratio","delta","old_us","new_us")})
            measures.update(lo=min(b["lo"],c["lo"]),hi=max(b["hi"],c["hi"]),
                            floor=min(b["floor"],c["floor"]))
        outcome=label(ready,stable,measures.get("lo"),measures.get("hi"))
        scale=b["m"]*b["n"]
        yield dict(**entry,valid=int(ready),stable=int(stable),actual=int(a["penalty"]==a["native"]),
                   alarm=int(alarm),joint=int(alarm and outcome=="loss"),label=outcome,
                   plus2=int(outcome=="loss" and measures["floor"]>2),below=(b["below"]+c["below"])/(2*scale),
                   zeros=(b["zeros"]+c["zeros"])/(2*scale),
                   delta0=a.get("delta"),ratio0=a.get("ratio"),**measures)


def contrasts(pairs,main):
    reference={tuple(r[k] for k in GROUP)+(r["penalty"],):r for r in main}
    assert len(reference)==len(main)
    for k,group in sorted(by(pairs,(*GROUP,"other","target")).items()):
        assert len(group)==6 and {(x["run"],x["ref"]) for x in group}==set(product(range(3),("old","aa")))
        base=k[:-2]
        a,b=(reference[base+(p,)] for p in (100,k[-2]))
        ready=all(x["valid"] for x in group)
        held=[x for x in group if x["run"]!=0]
        stable=ready and all(x["stable"] for x in held)
        assert ready==bool(a["valid"] and b["valid"])
        measures={}
        if ready:
            measures=dict(ratio=mean(x["ratio"] for x in held if x["ref"]=="old"),
                          lo=min(x["lo"] for x in held),hi=max(x["hi"] for x in held),
                          lower=min(x["lower"] for x in held),upper=max(x["upper"] for x in held))
        verdict=diff(ready,stable,measures.get("lo"),measures.get("hi"))
        strict=diff(ready,stable,measures.get("lower"),measures.get("upper"))
        assert strict in ("unresolved",verdict)
        yield dict(**dict(zip((*GROUP,"other","target"),k)),valid=int(ready),stable=int(stable),
                   exact=int(all(x["exact"] for x in group)),gold=int(all(x["gold"] for x in group)),
                   at100=a["label"],at_other=b["label"],**measures,label=verdict,strict=strict)


def counts(contrasts):
    keys=("pr","phase","role","other","target")
    for k,items in sorted(by(contrasts,keys).items()):
        assert len(items)==98
        for dt in (*TYPES,"all"):
            t=[q for q in items if dt=="all" or q["dtype"]==dt]
            a=Counter(y["label"] for y in t)
            strict=Counter(y["strict"] for y in t)
            cats=("larger","smaller","bounded","unresolved","invalid","unstable")
            yield dict(**dict(zip(keys,k)),dtype=dt,n=len(t),exact=sum(x["exact"] for x in t),
                       gold=sum(x["gold"] for x in t),both=sum(x["exact"]*x["gold"] for x in t),
                       exact_larger=sum(x["exact"] and x["gold"] and x["label"]=="larger" for x in t),
                       loss100=sum(x["at100"]=="loss" and x["stable"] for x in t),
                       loss_other=sum(x["at_other"]=="loss" and x["stable"] for x in t),
                       **{v:a[v] for v in cats},**{"strict_"+v:strict[v] for v in cats})


def totals(cases):
    keys=("pr","phase","dtype")
    for k,q in sorted(by([x for x in cases if x["actual"]],keys).items()):
        assert len(q)==144
        for role in ("all","plain","shift","borrow","none"):
            g=[t for t in q if role=="all" or t["role"]==role or (role=="plain" and t["role"]!="shift")]
            h=Counter(t["label"] for t in g)
            yield dict(**dict(zip(keys,k)),role=role,n=len(g),plus2=sum(t["plus2"] for t in g),
                       joint=sum(t["joint"] for t in g),**{k:h[k] for k in ("loss","gain","other","invalid","unstable")})


def represent(cases):
    """Post-hoc one-per-shape diagnostic with exact unit-level expectations."""
    keys=("pr","phase","dtype","m","n")
    for vals,g in sorted(by([x for x in cases if x["actual"]],keys).items()):
        cfg=dict(zip(keys,vals))
        ordered=sorted(g,key=lambda t:t["site"])
        shift=[t for t in ordered if t["role"]=="shift"]
        choices=dict(first=ordered[:1],last=ordered[-1:],second=ordered[1:2] or ordered[:1],
                     masked=shift[:1] or ordered[:1],uniform=ordered)
        assert not shift or (ordered[0]["role"]!="shift" and choices["second"]==choices["masked"]
                             and ordered[-1]["role"]=="shift")
        positive=any(t["label"]=="loss" for t in ordered)
        unknown=not positive and any(t["label"] in ("invalid","unstable") for t in ordered)
        for strategy,z in choices.items():
            alarm=mean(t["alarm"] for t in z)
            joint=mean(t["joint"] for t in z)
            yield dict(**cfg,strategy=strategy,site=None if strategy=="uniform" else z[0]["site"],
                       positions=len(ordered),mixed=int(bool(shift)),positive=int(positive),unknown=int(unknown),
                       alarm=alarm,located=joint,unconfirmed=alarm-joint,
                       selected=mean(t["label"]=="loss" for t in z))


def strategy(per_shape):
    unit=[]
    for k,g in sorted(by(per_shape,("pr","phase","dtype","strategy")).items()):
        assert len(g)==24 and sum(t["mixed"] for t in g)==16 and sum(t["positions"] for t in g)==144
        unit.append(dict(pr=k[0],phase=k[1],dtype=k[2],strategy=k[3],tests=len(g),
                         **{m:sum(t[m] for t in g) for m in ("positive","unknown","alarm","located","unconfirmed","selected")},
                         harmful=int(any(t["positive"] for t in g)),joint=1-prod(1-t["located"] for t in g)))
    for (phase,method),group in sorted(by(unit,("phase","strategy")).items()):
        assert len(group)==len(CHANGES)*2
        for pr in (*CHANGES,"all"):
            q=[t for t in group if pr=="all" or pr==t["pr"]]
            yield dict(phase=phase,strategy=method,pr=pr,units=len(q),
                       **{k:sum(t[k] for t in q) for k in
                          ("tests","positive","unknown","selected","located","alarm","unconfirmed","harmful","joint")})


def report(root=RESULTS,dest=ROOT):
    builds=validate_manifest(root)
    runs=[]
    pairs=[]
    checks=[]
    for model,r in product(MODELS,range(3)):
        for detail,valid,times,marks in job(model,r,root/"shift",builds):
            extract(detail,valid,times,marks,runs,pairs,checks)
    expected=sum(len(levels(t,p)) for t in sites() for p in CHANGES)*len(TYPES)
    assert expected==3596 and len(checks)==3*expected
    main=list(summarize(runs))
    changes=list(contrasts(pairs,main))
    assert len(main)==2*expected and len(changes)==98*4*2*2*3*3
    reps=list(represent(main))
    work=list(strategy(reps))
    for name,table in (("checks",checks),("runs",runs),("cases",main),("paired",pairs),
                       ("changes",changes),("counts",list(counts(changes))),("native",list(totals(main))),
                       ("shapes",reps),("policy",work)):
        write_csv(dest/f"shift_{name}.csv",table)
    return work


if __name__=="__main__":
    for t in report():
        if t["pr"]=="all" and t["phase"]=="cold":
            print(t["strategy"],t["positive"],t["located"],t["joint"])
