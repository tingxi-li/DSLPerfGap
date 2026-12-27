"""Speed-only decision bounds versus fixed-budget first warnings on the same PRs."""
from collections import Counter,defaultdict
from itertools import groupby
from math import isclose,isfinite

from .budget_replay import (AUDIT,COUNTS,DUPLICATE,LEGACY,MODES,POLICIES,ROOT,VALUES,earlier,
                            later,recover,score,subject)
from .build import HERE
from .design import read
from .graph_report import by
from .lanes_report import FROZEN
from .ledger import CODE
from .stats import write_csv

TARGETS={"I":"ggml","J":"ort","K":"aten","L":"lanes","M":"lm"}
PRIMARY={**MODES,"L":"graph","M":"graph"}
MARGINS=("relative","plus2")
EPS=1e-10


def extra(frame,dest,name,gate_rows,cells):
    assert frame in ("L","M")
    url_file=name+("_revisions.csv" if frame=="L" else "_pairs.csv")
    urls={t["pr"]:t["url"] for t in read(HERE/url_file)}
    archive=by([t for t in read(dest/(name+"_strategies.csv"))
                if t["gate"]=="dev" and t["unit"]=="queries" and t["phase"]=="graph"],("pr",))
    for p,g in sorted(gate_rows.items(),key=lambda z:int(z[0])):
        t=subject(frame,p,urls[p],p,"graph",g["complete"],g["primary"],g["repeated"],
                  g["harm"],g["harms"],g["n_held"],g["evidence"])
        assert t["admitted"]==bool(archive[p,])
        yield t,list(score(t,cells[p],archive[p,])) if t["admitted"] else []


def evidence(dest=ROOT,include="IJKLM"):
    # Re-use all existing decision gates and actual ranked queries.
    earlier_cases=defaultdict(list)
    earlier_prs={}
    for part in ("prs.csv","native_prs.csv","replication/prs.csv"):
        for z in read(dest/part):
            k=CODE[z["study"]],z["id"]
            assert k not in earlier_prs
            earlier_prs[k]=z
    for part in ("pairs.csv","native_cells.csv","replication/pairs.csv"):
        for z in read(dest/part):
            if z["dev"]=="0":
                earlier_cases[CODE[z["study"]],z["id"]].append(z)
    for t,strategies in earlier(dest):
        k=t["frame"],t["identifier"]
        p=earlier_prs[k]
        x=earlier_cases[k]
        speed=p["gain0" if k[0]=="E" else "dev_gain"]
        yield t,p["operation"],p.get("series","native"),speed,x,strategies
    for f in include:
        name=TARGETS[f]
        ph=PRIMARY[f]
        def matched(t):
            return (t.get("queries","all")=="all" and t.get("phase",ph)==ph and
                    t.get("relation","primary")=="primary")
        kind="anchor" if f=="I" else "dev"
        g={z["pr"]:z for z in read(dest/f"{name}_gates.csv") if matched(z) and z["gate"]==kind}
        runs=by([z for z in read(dest/f"{name}_runs.csv") if matched(z)],("pr","index"))
        cells=defaultdict(list)
        ops={}
        if f=="I":
            ops={q["pr"]:q["op"] for q in read(HERE/"ggml_revisions.csv")}
        for z in read(dest/f"{name}_cells.csv"):
            if z["dev"]=="1" or z["core"]!="1" or not matched(z):
                continue
            p=z["pr"]
            if f!="I":
                ops[p]=z["op"]
            cells[p].append(z)
            if not int(g[p]["primary"]):
                continue
            a,b,c=sorted(runs[p,z["index"]],key=lambda q:int(q["run"]))
            assert all(int(v["valid"]) for v in (a,b,c))
            assert float(z["ratio0"])==float(a["ratio"])
            assert bool(int(z["harmed"]))==(min(float(t["lo"]) for t in (b,c))>1.20)
            harm2=int(int(z["harmed"]) and min(float(t["delta_lo"]) for t in (b,c))>2)
            if f!="I":
                assert int(z["harm2"])==harm2
            z.update(harm2=harm2,delta0=float(a["delta"]))
        seq=later(f,ph,dest) if f in MODES else extra(f,dest,name,g,cells)
        for t,strategies in seq:
            p=t["pr"]
            assert len(cells[p])==16
            yield t,ops[p],name,g[p]["speed0"],cells[p],strategies


def aggregate(dest=ROOT,include="IJKLM"):
    attempts,signals=[],[]
    for origin,op,series,speed,queries,values in evidence(dest,include):
        p=dict(origin,op=op,series=series,score=float(speed) if speed else None)
        p["selected"]=int(p["url"]!=DUPLICATE or p["frame"]=="A")
        p["state"]=("ineligible" if not p["eligible"] else "below_gate" if not p["admitted"]
                    else "confirmed" if p["harm"] else "no_confirmation")
        attempts.append(p)
        if not p["admitted"]:
            continue
        assert p["score"]>=1.10-EPS and isfinite(p["score"])
        assert len(queries)==p["n"]
        p.update(plus2=int(any(int(x["harm2"]) for x in queries)),
                 alarms=sum(int(x["alarm"]) for x in queries),plus2_n=sum(int(x["harm2"]) for x in queries))
        index={(z["policy"],z["budget"]):z for z in values}
        for label in MARGINS:
            test=queries
            if label=="plus2":
                test=[dict(t,alarm=int(int(t["alarm"]) and float(t["delta0"])>2),harmed=t["harm2"])
                      for t in queries]
            for policy in POLICIES:
                for k in COUNTS:
                    t=recover(test,policy,k)
                    v=index[policy,k]
                    if label=="relative":
                        assert all(isclose(t[f],v[f],abs_tol=EPS) for f in AUDIT)
                    s=dict(frame=p["frame"],url=p["url"],pr=p["pr"],selected=p["selected"],target=label,
                           policy=policy,budget=k,transfer=int(policy==FROZEN[k]),
                           harm=p["harm" if label=="relative" else "plus2"],**t)
                    assert isclose(s["hit"]+s["miss"],s["harm"],abs_tol=EPS)
                    signals.append(s)
    return attempts,signals


def curve(items,label):
    """One point per *distinct* score, after rejecting all subjects at that score."""
    blocked=outside=0
    yield dict(at_most=None,hit=0,unsupported=0,blocked=0)
    for score,part in groupby(sorted(items,key=lambda z:z["score"]),key=lambda z:z["score"]):
        for p in part:
            blocked+=1
            outside+=1-p[label]
        yield dict(at_most=score,hit=blocked-outside,unsupported=outside,blocked=blocked)


def envelope(points,cap):
    """Return the best deterministic and mixed threshold yields at cap."""
    assert cap>=-EPS and cap<=points[-1]["unsupported"]+EPS
    # Retain the most effective score boundary for each unsupported count.
    top={t["unsupported"]:t for t in points}
    left=[x for x in top if x<=cap+EPS]
    right=[x for x in top if x>cap+EPS]
    x0=max(left)
    best=(top[x0]["hit"],x0,x0,0.)
    for x in left:
        for y in right:
            alpha=max(0.,(cap-x)/(y-x))
            hit=(1-alpha)*top[x]["hit"]+alpha*top[y]["hit"]
            if hit>best[0]+EPS:
                best=(hit,x,y,alpha)
    opt,x,y,alpha=best
    assert (1-alpha)*x+alpha*y<=cap+EPS and 0<=alpha<=1
    return dict(deterministic=top[x0]["hit"],at_most=top[x0]["at_most"],mixed=opt,
                left=top[x]["at_most"],right=top[y]["at_most"],weight=alpha)


def subsets(attempts,include):
    clean=[p for p in attempts if p["selected"]]
    for f in LEGACY+include:
        yield f,[p for p in attempts if p["frame"]==f]
    yield "A_new",[p for p in clean if p["frame"]=="A" and p["series"]=="new"]
    yield "early",[p for p in clean if p["frame"] in LEGACY]
    if set(include)>={"I","J","K"}:
        yield "IJK",[p for p in clean if p["frame"] in "IJK"]
    if "L" in include and "M" in include:
        yield "LM",[p for p in clean if p["frame"] in "LM"]
    if include:
        later=[p for p in clean if p["frame"] in include]
        yield "review",later
        yield "readmitted",[p for p in later if p["repeated"]]
        for repo in sorted({q["repository"] for q in later}):
            yield "review_except_"+repo,[p for p in later if p["repository"]!=repo]
    yield "inventory",clean


def analyze(attempts,signals,include="IJKLM"):
    lookup={(q["frame"],q["url"],q["target"],q["policy"],q["budget"]):q for q in signals}
    assert len(lookup)==len(signals)
    reviews,cutoffs,choices=[],[],[]
    for name,items in subsets(attempts,include):
        if not items:
            continue
        assert len({t["url"] for t in items})==len(items)
        primary=[t for t in items if t["admitted"]]
        stats=dict(subset=name,attempted=len(items),eligible=sum(x["eligible"] for x in items),
                   admitted=len(primary),harm=sum(p["harm"] for p in primary),plus2=sum(p["plus2"] for p in primary),
                   repeated=sum(p["repeated"] for p in primary),repeated_harm=sum(
                       p["harm"]*p["repeated"] for p in primary),queries=sum(p["n"] for p in primary),
                   inputs=sum(p["losses"] for p in primary),inputs2=sum(p["plus2_n"] for p in primary),
                   projects=len({q["repository"] for q in items}),
                   harm_projects=len({q["repository"] for q in primary if q["harm"]}))
        reviews.append(stats)
        if not primary or name=="inventory":
            continue
        for target,field in zip(MARGINS,("harm","plus2"),strict=True):
            pts=list(curve(primary,field))
            n=len(primary)
            harm=sum(p[field] for p in primary)
            assert pts[-1]["blocked"]==n and pts[-1]["hit"]==harm
            supported=min(pt["unsupported"] for pt in pts if pt["hit"]==harm)
            for pt in pts:
                cutoffs.append(dict(subset=name,target=target,n=n,harm=harm,**pt))
            for k in COUNTS:
                for policy in POLICIES:
                    sample=[lookup[p["frame"],p["url"],target,policy,k] for p in primary]
                    sums={f:sum(z[f] for z in sample) for f in VALUES}
                    threshold=envelope(pts,sums["false"])
                    choices.append(dict(subset=name,target=target,n=n,harm=harm,budget=k,policy=policy,
                                        transfer=int(policy==FROZEN[k]),**sums,**threshold,
                                        excess=sums["hit"]-threshold["mixed"],cost_to_avoid_all=supported,
                                        mean_s=sums["seconds"]/n))
    return dict(inventory=attempts,counts=reviews,alarms=signals,cutoffs=cutoffs,decisions=choices)


def main(dest=ROOT):
    attempts,signals=aggregate(dest)
    assert len(attempts)==175 and len({x["url"] for x in attempts})==sum(x["selected"] for x in attempts)==174
    assert Counter(t["frame"] for t in attempts)==Counter(dict(A=60,B=34,C=6,D=14,E=6,F=3,I=9,J=20,K=8,L=7,M=8))
    tables=analyze(attempts,signals)
    for name,t in tables.items():
        write_csv(dest/f"frontier_{name}.csv",t)
    for v in tables["counts"]:
        if v["subset"] in ("inventory","early","review","IJK","LM"):
            print(v)


if __name__=="__main__":
    main()
