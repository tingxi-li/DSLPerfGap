"""Compare the two launches, six readouts, and all original and follow-up workloads."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT
from .light_clock_design import ARMS,BLOCKS,PRS,RANK,READOUTS,TESTS
from .light_clock_suite import checked
from .light_decisions import enough
from .stats import write_csv

LABELS=("gain","loss","inside","open","invalid","unstable","late")
SAMPLES=("all","public","extra","flagged","reversed","repeated")
DIRECT_EFFECTS=("buffers","prepare")


def change(x,y):
    ratios=sorted(Q(v,u) for u,v in zip(x,y,strict=True))
    gaps=sorted(Q(v-u,1000000) for u,v in zip(x,y,strict=True))
    z=dict(ratio=median(ratios),gap=median(gaps),before=median(x)/1e6,after=median(y)/1e6)
    for tag,k in (("",11),("joint_",RANK)):
        for prefix,vals in (("",ratios),("d",gaps)):
            z[tag+prefix+"lo"]=vals[k-1]
            z[tag+prefix+"hi"]=vals[-k]
    return z


def measure(time,clock):
    ticks={a:enough(time["samples"][clock][a]) for a in ARMS}
    late=sum(not x for a in ARMS for x in time["pending"][a]) if clock=="lead" else 0
    for name,(target,controls) in TESTS.items():
        prefix="g_" if name=="graph" else ""
        aa=change(ticks[prefix+"old"],ticks[prefix+"aa"])
        good=Q(20,21)<=aa["ratio"]<=Q(21,20) or abs(aa["gap"])<2
        z=dict(test=name,clock=clock,late=late,stable=int(good),control_ratio=aa["ratio"],control_gap=aa["gap"])
        for ref,k in zip(controls,("first","second")):
            for key,v in change(ticks[ref],ticks[target]).items():
                z[k+"_"+key]=v
        yield z


def label(test,lo,hi,dlo,dhi):
    if test in DIRECT_EFFECTS:
        return ("gain" if hi<Q(95,100) and dhi<-2 else "loss" if lo>Q(105,100) and dlo>2 else "open")
    if lo>Q(6,5):
        return "loss"
    if hi<Q(10,11):
        return "gain"
    if lo>Q(10,11) and hi<Q(11,10):
        return "inside"
    return "open"


def decision(clock,test,valid,runs):
    out=dict(test=test,clock=clock,valid=int(valid))
    if not valid:
        return dict(**out,label="invalid",joint_label="invalid")
    assert [x["run"] for x in runs]==[0,1,2] and all(t["test"]==test and t["clock"]==clock for t in runs)
    confirm=runs[1:]
    refs=("first",) if test in DIRECT_EFFECTS else ("first","second")
    stable=all(x["stable"] for x in confirm)
    late=sum(x["late"] for x in confirm)
    out.update(stable=int(stable),late=late)
    for t in runs:
        out["ratio"+str(t["run"])]=t["first_ratio"]
    for k in ("before","after","gap","ratio"):
        out[k]=median(t["first_"+k] for t in confirm)
    for prefix in ("","joint_"):
        def bound(fn,key):
            return fn(t[v+"_"+prefix+key] for t in confirm for v in refs)
        lo,hi,dlo,dhi=bound(min,"lo"),bound(max,"hi"),bound(min,"dlo"),bound(max,"dhi")
        kind="late" if late else "unstable" if not stable else label(test,lo,hi,dlo,dhi)
        out.update({prefix+k:v for k,v in (("lo",lo),("hi",hi),("dlo",dlo),("dhi",dhi),("label",kind),
                                          ("plus2",int(kind=="loss" and dlo>2)))})
    return out


def panel(c,prior,effects):
    extra=c["source"]!="public"
    def get(mode,test):
        return effects[mode,test]["label"]
    reverse=get("wall","graph")=="gain" and get("wall","new")=="loss"
    opposite=get("wall","graph")=="loss" and get("wall","new")=="gain"
    earlier=prior["status"]=="loss"
    z=dict(**c,prior=prior["status"],prior_ratio=prior["ratio"],extra=int(extra),public=int(not extra),
           flagged=int(extra and earlier),reversed=int(reverse),opposite=int(opposite),repeated=int(extra and earlier and reverse))
    for phase in READOUTS:
        for arm in TESTS:
            label=phase+"_"+arm
            t=effects[phase,arm]
            z[label]=t["label"]
            z[label+"_joint"]=t["joint_label"]
            for k in ("ratio","before","after","gap"):
                if k in t:
                    z[label+"_"+k]=t[k]
    return z


def rollup(menu):
    for p in PRS:
        for sample in SAMPLES:
            group=[t for t in menu if t["pr"]==p and (sample=="all" or t[sample])]
            for mode in READOUTS:
                for test in TESTS:
                    key=mode+"_"+test
                    out=dict(pr=p,sample=sample,mode=mode,test=test,n=len(group),
                             opposite=sum(t["opposite"] for t in group),reversed=sum(t["reversed"] for t in group))
                    for scheme,suffix in (("",""),("joint_","_joint")):
                        count=Counter(t[key+suffix] for t in group)
                        assert count.keys()<=set(LABELS)
                        for name in LABELS:
                            out[scheme+name]=count[name]
                    ok=[t for t in group if t[key] not in ("invalid","unstable","late")]
                    out["eligible"]=len(ok)
                    for k in ("ratio","before","after","gap"):
                        out[k]=median(t[key+"_"+k] for t in ok) if ok else ""
                    yield out


def tables(root=RESULTS,dest=ROOT):
    prior={(int(t["pr"]),int(t["index"])):t for t in read(dest/"light_inputs.csv")
           if int(t["pr"]) in PRS and t["phase"]=="eager"}
    assert len(prior)==141
    groups=defaultdict(list)
    records,runs,effects,menu=[],[],[],[]
    for p in PRS:
        for r in (3,0,1,2):
            path=root.parent/"attempts/light_clock_preflight" if r==3 else root/"light_clock"
            logs,bad=checked(path,p,r)
            if r==3:
                assert not bad
            for g in logs:
                c=g[0]["case"]
                j=c["index"]
                assert {k:str(v) for k,v in c.items()}=={k:prior[p,j][k] for k in c}
                info=g[1]
                time=next((t for t in g if t["kind"]=="time"),None)
                row=dict(**c,run=r,valid=int(g[-1]["valid"]),seconds=g[-1]["seconds"],
                         old_nodes=len(info["nodes"]["old"]),new_nodes=len(info["nodes"]["new"]),
                         buffers=len(info["binding"]["buffers"]),matched=int(info["binding"]["match"]),
                         submitted=sum(sum(z) for z in time["pending"].values()) if time else "",
                         blocks=BLOCKS if time else 0)
                groups[p,j].append(row)
                records.append(row)
                if time:
                    for mode in READOUTS:
                        runs.extend(dict(pr=p,index=j,run=r,**u) for u in measure(time,mode))
    lookup=defaultdict(list)
    for q in runs:
        lookup[q["pr"],q["index"],q["clock"],q["test"]].append(q)
    for (p,i),group in sorted(groups.items()):
        assert [x["run"] for x in group]==[3,0,1,2]
        c={k:group[0][k] for k in ("pr","index","source","size","params","stratum")}
        valid=all(x["valid"] for x in group)
        d={}
        for mode in READOUTS:
            for test in TESTS:
                result=decision(mode,test,valid,lookup[p,i,mode,test])
                effects.append(dict(**c,**result))
                d[mode,test]=result
        menu.append(panel(c,prior[p,i],d))
    assert len(records)==564 and len(menu)==141 and len(effects)==5076
    assert [sum(t["flagged"] for t in menu if t["pr"]==p) for p in PRS]==[29,24]
    return dict(records=records,runs=runs,effects=effects,menu=menu,summary=list(rollup(menu)))


def main(root=RESULTS,dest=ROOT):
    data=tables(root,dest)
    for name,group in data.items():
        rows=[{k:float(v) if isinstance(v,Q) else v for k,v in t.items()} for t in group]
        write_csv(dest/f"light_clock_{name}.csv",rows)
    for p in PRS:
        q=[t for t in data["menu"] if t["pr"]==p]
        print(p,"settings",len(q),"graph gain / direct loss",sum(t["reversed"] for t in q),
              "opposite",sum(t["opposite"] for t in q))


if __name__=="__main__":
    main()
