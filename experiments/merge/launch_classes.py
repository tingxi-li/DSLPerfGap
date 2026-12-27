"""Coverage of recorded CUDA launch descriptors on historical and actual input menus."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from math import comb,prod
from statistics import mean

from .design import read
from .framework_design import features
from .framework_public import S
from .graph_report import ROOT,by
from .stats import write_csv

CRITERIA=("alarm","loss","joint")
RULES=("proxy","functions","grid","combined")
COSTS=("setup","mean_cost","first_cost","uniform_cost","prefix_cost","given_cost")


def joined(q):
    return "|".join(str(x) for x in q)


def historical(dest):
    runs=by([t for t in read(dest/"framework_runs.csv") if t["phase"]=="graph"],("pr","index"))
    props={t["pr"]:t for t in read(dest/"framework_changes.csv") if t["phase"]=="graph" and t["complete"]=="1"}
    trial=[t for t in read(dest/"framework_inputs.csv") if t["phase"]=="graph" and t["core"]=="1" and t["pr"] in props]
    assert len(props)==37 and len(trial)==37*17
    for (p,),v in sorted(by(trial,("pr",)).items()):
        pr=props[p]
        rows=[]
        for q in sorted(v,key=lambda x:int(x["index"])):
            obs=sorted(runs[p,q["index"]],key=lambda t:t["run"])
            assert len(obs)==3 and all(t["valid"]=="1" for t in obs)
            f=lambda t:(t["trace_old"],t["trace_new"])
            g=lambda t:(t["full_old"],t["full_new"])
            assert f(obs[0])==(q["old_path"],q["new_path"])
            tag=q["stratum"]
            assert tag and f(obs[0])[0] and g(obs[0])[0]
            rows.append(dict(index=int(q["index"]),dev=int(q["dev"]),x=q["m"]+"x"+q["n"],t=q["t"],
                             proxy=tag,functions=f(obs[0]),grid=g(obs[0]),combined=(g(obs[0]),tag),
                             changed_f=int(len(set(map(f,obs)))>1),changed_g=int(len(set(map(g,obs)))>1),
                             unknown=0,unavailable=0,setup=float(q["setup_s"]),wall=float(q["wall_s"]),
                             alarm=int(q["alarm"]),loss=int(q["harmed"]),gain=int(q["gain"]),
                             stricter=int(q["robust"]),better=int(q["strict_gain"])*int(q["stable"])))
        assert [t["index"] for t in rows]==list(range(17))
        assert [t["index"] for t in rows if t["dev"]]==[0]
        assert int(pr["harm"])==int(any(x["loss"] for x in rows[1:]))
        yield dict(pr=p,op=pr["op"],project=pr["project"],gate=int(pr["primary"]),
                   phase="graph",dtype="all"),rows[1:],rows[0]


def activations(dest):
    records=[t for t in read(dest/"vtrace_checks.csv") if t["batch"]=="1" and t["input"]=="real"]
    runs=by(records,("pr","dtype","site"))
    cells=[t for t in read(dest/"vtrace_cases.csv") if t["batch"]=="1" and t["input"]=="real"]
    assert len(records)==11984*3 and len(cells)==11984*2
    for (p,dt,phase),v in sorted(by(cells,("pr","dtype","phase")).items()):
        a=v[0]
        items=[]
        for q in sorted(v,key=lambda t:int(t["site"])):
            idx=int(q["site"])
            m,n=int(q["m"]),int(q["n"])
            obs=sorted(runs[p,dt,q["site"]],key=lambda t:t["run"])
            ready=[u for u in obs if u["status"]=="ready"]
            ok=int(len(ready)==3)
            assert len(obs)==3 and ok==int(q["valid"])
            f=lambda t:(t["old_path"],t["new_path"])
            g=lambda t:(t["old_launch"],t["new_launch"])
            tag=features(int(p),S(m,n,dt))[2]
            label=None if obs[0]["status"]=="ready" else ("missing",idx)
            trace=label or f(obs[0])
            grid=label or g(obs[0])
            items.append(dict(index=idx,dev=0,x=f"{m}x{n}",t=dt,proxy=tag,functions=trace,grid=grid,
                              combined=(grid,tag),shape=(m,n),
                              changed_f=int(len(set(map(f,ready)))>1),changed_g=int(len(set(map(g,ready)))>1),
                              unavailable=int(bool(label)),unknown=1-int(q["stable"]),alarm=int(q["alarm"]),
                              loss=int(q["label"]=="loss"),gain=int(q["label"]=="gain"),
                              stricter=int(q["strict"]=="loss"),better=int(q["strict"]=="gain")))
        yield dict(pr=p,op=a["op"],project=a["project"],gate=int(a["gate"]),phase=phase,dtype=dt),items,None


def partition(rows,rule,anchor=None):
    unique=set()
    out=defaultdict(list)
    for t in rows:
        assert t["index"] not in unique and not t["dev"]
        unique.add(t["index"])
        out[t[rule]].append(t)
    free=anchor[rule] if anchor else None
    return [(key==free,sorted(v,key=lambda t:t["index"])) for key,v in out.items()]


def probability(cells,indicator):
    """Probability of at least one event under independent choices by class."""
    return 1-prod((Fraction(sum(not t[indicator] for t in group),len(group))
                   for free,group in cells if not free),start=Fraction(1))


def uniform(n,h,k):
    assert n>=k>=0 and n>=h>=0
    return 1-Fraction(comb(n-h,k),comb(n,k))


def coverage(items,rule,anchor=None,strict=False):
    rows=[]
    for t in items:
        a=t.copy()
        if strict:
            a["loss"],a["gain"]=a["stricter"],a["better"]
        assert not (a["loss"] and a["gain"])
        a["joint"]=int(a["loss"] and a["alarm"])
        rows.append(a)
    assert rows==sorted(rows,key=lambda x:x["index"])
    cells=partition(rows,rule,anchor)
    required=[t for free,t in cells if not free]
    k=len(required)
    n=len(items)
    assert 0<=k<=len(cells)<=n
    members=[]
    for free,group in cells:
        drops=[t["index"] for t in group if t["loss"]]
        wins=[t["index"] for t in group if t["gain"]]
        alarms=[t["index"] for t in group if t["alarm"]]
        members.append(dict(group=group[0]["index"],n=len(group),free=int(free),indices=joined(t["index"] for t in group),
                            losses=joined(drops),gains=joined(wins),alarms=joined(alarms),
                            n_loss=len(drops),n_gain=len(wins),mixed=int(bool(wins and drops)),cross=len(drops)*len(wins),
                            joint=sum(t["joint"] for t in group),unknown=sum(t["unknown"] for t in group)))
    loss=any(t["loss"] for t in rows)
    charged=rule not in ("proxy","shape")
    out=dict(n=n,k=k,classes=len(cells),waived=len(cells)-k,affected=int(loss),
             incomplete=sum(t["unknown"] for t in rows),unavailable=sum(t["unavailable"] for t in rows),
             unknown=int(not loss and any(t["unknown"] for t in rows)),
             changed_f=sum(t["changed_f"] for t in rows),changed_g=sum(t["changed_g"] for t in rows),
             collisions=sum(t["mixed"] for t in members),mixed=int(any(t["mixed"] for t in members)),
             opposite=sum(t["cross"] for t in members),
             shared=sum(t["n"] for t in members if t["n"]>1),first=joined(q[0]["index"] for q in required))
    if "setup" in rows[0]:
        upfront=sum(t["setup"] for t in rows) if charged else 0
        def work(t):
            return t["wall"]+(0 if charged else t["setup"])
        out.update(setup=upfront,mean_cost=upfront+sum(mean(work(t) for t in grp) for grp in required),
                   first_cost=upfront+sum(work(q[0]) for q in required),
                   uniform_cost=upfront+k*mean(work(t) for t in rows),
                   given_cost=k*mean(t["setup"]+t["wall"] for t in rows),
                   prefix_cost=upfront+sum(work(t) for t in rows[:k]))
    for key in CRITERIA:
        hits=sum(t[key] for t in rows)
        avg=probability(cells,key)
        random=uniform(n,hits,k)
        miss=[next((t["index"] for t in grp if not t[key]),None) for grp in required]
        forced=None in miss
        possible=any(t[key] for grp in required for t in grp)
        assert int(forced)<=avg<=int(possible)
        assert (avg==1)==forced and (avg>0)==bool(possible)
        out.update({key+"_"+field:v for field,v in dict(
            hits=hits,forced=int(forced),possible=int(possible),example="" if forced else joined(miss),
            avg=float(avg),exact=str(avg),uniform=float(random),baseline=str(random),
            first=int(any(grp[0][key] for grp in required)),prefix=int(any(t[key] for t in rows[:k]))).items()})
    out["silent"]=int(loss and not out["alarm_forced"])
    out["avoidable"]=int(loss and not out["joint_forced"])
    out["missed"]=float(loss)-out["joint_avg"]
    assert out["joint_avg"]<=out["alarm_avg"] and out["joint_avg"]<=out["loss_avg"]
    return out,members


def totals(records):
    keys=("phase","dtype_scope","endpoint","anchor","rule")
    for k,group in sorted(by(records,keys).items()):
        for title,sub in (("all",group),("gate",[t for t in group if t["gate"]])):
            fields=["n","k","classes","waived","affected","incomplete","unavailable","unknown","changed_f",
                    "changed_g","collisions","mixed","opposite","shared","silent","avoidable","missed"]
            fields+=[f"{c}_{f}" for c in CRITERIA for f in ("hits","forced","possible","avg","uniform","first","prefix")]
            if "setup" in sub[0]:
                fields.extend(COSTS)
            yield dict(**dict(zip(keys,k)),subset=title,units=len(sub),prs=len({t["pr"] for t in sub}),
                       **{j:sum(t[j] for t in sub) for j in fields})


def main(vision=False,dest=ROOT):
    log=[]
    decisions=[]
    prefix="vtrace" if vision else "fw"
    for head,items,dev in (activations if vision else historical)(dest):
        for endpoint in ("primary","robust"):
            for anchor in (("none",) if vision else ("none","credit")):
                for rule in RULES+(("shape",) if vision else ()):
                    info=dict(**head,dtype_scope="separate" if vision else "both",endpoint=endpoint,anchor=anchor,rule=rule)
                    out,members=coverage(items,rule,dev if anchor=="credit" else None,endpoint=="robust")
                    decisions.append(dict(**info,**out))
                    log.extend(dict(**info,**v) for v in members)
    assert len(decisions)==(34*2*2*5 if vision else 37*2*2*4)
    for name,values in (("classes",log),("coverage",decisions),("adequacy",list(totals(decisions)))):
        write_csv(dest/f"{prefix}_launch_{name}.csv",values)
    print(len(decisions),"policies on units",len(log),"classes")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--vision",action="store_true")
    main(parser.parse_args().vision)
