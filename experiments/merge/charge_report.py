"""S. Confirmed location under elapsed and input limits, holding every ranking fixed."""
from math import isclose
from statistics import median

from .budget_portability import central
from .charge import FIELDS,LIMITS,STEPS,Input,statistics,ticks
from .design import read
from .frontier import PRIMARY,TARGETS,evidence
from .graph_report import ROOT,by
from .opportunities import pdf
from .policies import FIXED,POLICIES
from .stats import write_csv

INCLUDE="IJKLM"
TARGETS_S=("relative","plus2")
MAPPING={"started":"cases","completed":"completed","located":"located","alarms":"alarm",
         "seconds":"seconds","over":"over","over_s":"over_s"}
EPS=2e-8


def fresh(table,frame,dest):
    phase=PRIMARY[frame]
    return [z for z in read(dest/(TARGETS[frame]+"_"+table+".csv"))
            if z.get("phase",phase)==phase and z.get("queries","all")=="all" and
            z.get("relation","primary")=="primary"]


def inputs(dest,include):
    paid={}
    earlier={}
    for f in include:
        name="strategy" if f in "IJ" else "strategies"
        for z in fresh(name,f,dest):
            if z.get("gate","dev")=="dev":
                limit=float(z["budget"])
                key=f,z["pr"],z["policy"],z["unit"],limit
                assert key not in earlier
                earlier[key]=z
        for z in fresh("runs",f,dest):
            if int(z["valid"]):
                key=f,z["pr"],int(z["index"]),int(z["run"])
                assert key not in paid
                paid[key]=ticks(z["seconds"])
    for subject,op,_,_,q,_ in evidence(dest,include):
        f,p=subject["frame"],subject["pr"]
        if f not in include or not subject["admitted"]:
            continue
        base={k:subject[k] for k in ("frame","pr","url","repository","mode","repeated","tier")}
        assert len(q)==16
        q=sorted(q,key=lambda t:int(t["index"]))
        menus=[]
        for t in q:
            i=int(t["index"])
            costs=[paid[f,p,i,r] for r in range(3)]
            assert costs[0]==ticks(t["seconds0"])
            assert int(t["alarm"])==(float(t["ratio0"])>1.2)
            assert int(t["harm2"])<=int(t["harmed"])
            menus.append(dict(**base,index=i,op=op,alarm=int(t["alarm"]),harmed=int(t["harmed"]),
                              alarm2=int(t["alarm"]=="1" and float(t["delta0"])>2),harm2=int(t["harm2"]),
                              **{"cost_ns"+str(r):v for r,v in enumerate(costs)},
                              **{k:int(t[k]) for k in FIXED}))
        assert all(sorted(z[k] for z in menus)==list(range(1,17)) for k in FIXED)
        assert subject["harm"]==int(any(z["harmed"] for z in menus))
        table={(policy,unit,x):earlier[f,p,policy,unit,x] for policy in POLICIES for unit,x in LIMITS}
        yield base,menus,table


def replay(base,menus,reference):
    for target in TARGETS_S:
        fields=("alarm","harmed") if target=="relative" else ("alarm2","harm2")
        items=[Input(bool(q[fields[0]]),bool(q[fields[1]]),tuple(q["cost_ns"+str(i)] for i in range(3)))
               for q in menus]
        harm=int(any(q.label for q in items))
        for method in POLICIES:
            order=None if method=="uniform" else sorted(range(16),key=lambda j:menus[j][method])
            perf={rule:statistics(items,rule,order) for rule in STEPS}
            for unit,x in LIMITS:
                screen,stop,repeat=(perf[k][unit,x] for k in STEPS)
                assert screen["found"]+EPS>=stop["found"] and stop["found"]<=repeat["found"]+EPS
                assert screen["seconds"]<=stop["seconds"]+EPS<=repeat["seconds"]+2*EPS
                assert isclose(screen["alarms"],stop["alarms"],abs_tol=EPS)
                if unit=="queries":
                    assert isclose(screen["found"],stop["found"],abs_tol=EPS)
                for rule,values in zip(STEPS,(screen,stop,repeat),strict=True):
                    t=dict(**base,target=target,harm=harm,policy=method,unit=unit,budget=x,
                           rule=rule,**values,first_alert=screen["alarms"],lost_verification=screen["found"]-stop["found"],
                           recovered=repeat["found"]-stop["found"],extra_seconds=repeat["seconds"]-stop["seconds"])
                    if target=="relative" and rule=="alert":
                        archived=reference[method,unit,x]
                        for field,prior in MAPPING.items():
                            gap=values[field]-float(archived[prior])
                            if method!="uniform" or unit!="seconds":
                                assert abs(gap)<EPS,(t["pr"],field,gap)
                            t["gap_"+field]=gap
                    yield t


def subset(rows):
    yield "review",rows
    yield "repeated",[t for t in rows if t["repeated"]]
    for f in INCLUDE:
        yield f,[t for t in rows if t["frame"]==f]
    for repo in sorted({t["repository"] for t in rows}):
        yield "without_"+repo,[t for t in rows if t["repository"]!=repo]


def report(sample,name):
    # Compare realized fixed orders to the exact count law on this list of changes.
    for (rule,target,unit,x),group in sorted(by(sample,("rule","target","unit","budget")).items()):
        sets=by(group,("policy",))
        uniform=sets["uniform",]
        urls={v["url"] for v in uniform}
        harm=sum(t["harm"] for t in uniform)
        dist=pdf([v["found"] for v in uniform if v["harm"]])
        mean=sum(t["found"] for t in uniform)
        for m in POLICIES:
            part=sets[m,]
            assert len(part)==len(urls) and {t["url"] for t in part}==urls
            sums={v:sum(t[v] for t in part) for v in (*FIELDS,"first_alert","lost_verification",
                                                    "recovered","extra_seconds")}
            assert isclose(sums["found"]+sums["miss"],harm,abs_tol=EPS)
            adjusted=tail=None
            if m!="uniform":
                assert int(sums["found"])==sums["found"]
                tail=min(1.,sum(dist[int(sums["found"]):]))
                if name=="review":
                    adjusted=min(1.,tail*len(STEPS)*len(FIXED)*len(LIMITS)*len(TARGETS_S))
            yield dict(subset=name,target=target,rule=rule,unit=unit,budget=x,policy=m,n=len(urls),
                       harm=harm,**sums,mean_s=sums["seconds"]/len(part),
                       miss_rate=sums["miss"]/harm if harm else None,uniform=mean,
                       over_random=sums["found"]-mean,q025=central(dist,.025),q975=central(dist,.975),
                       tail=tail,adjusted=adjusted)


def study(dest,include):
    menus,raw=[],[]
    for base,cases,table in inputs(dest,include):
        menus.extend(cases)
        raw.extend(replay(base,cases,table))
    n=len({z["url"] for z in menus})
    assert len(menus)==n*16 and len(raw)==n*len(TARGETS_S)*len(STEPS)*len(LIMITS)*len(POLICIES)
    totals=[v for name,part in subset(raw) if part for v in report(part,name)]
    return dict(menus=menus,decisions=raw,summary=totals)


def main(dest=ROOT):
    tables=study(dest,INCLUDE)
    for k,z in tables.items():
        write_csv(dest/f"charge_{k}.csv",z)
    gaps=[abs(t["gap_located"]) for t in tables["decisions"]
          if t["unit"]=="seconds" and t["policy"]=="uniform" and "gap_located" in t]
    print("S",len(tables["menus"]),"queries, MC location absolute differences",median(gaps),max(gaps))


if __name__=="__main__":
    main()
