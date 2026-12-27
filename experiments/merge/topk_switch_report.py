"""Whole PR effects and specialization interactions within the compiled merge."""
from collections import Counter
from fractions import Fraction
from statistics import median,mean

from .build import RESULTS
from .graph_report import ROOT,by
from .framework_check import validate_manifest
from .stats import lower_rank,write_csv
from .shift_report import ticks
from .tail_order_report import label
from .topk_switch_check import job
from .topk_switch_design import ORDERS,SPECIAL,PREP,TESTS,plan,settings

FAMILY=48*2*2*2*(7*2*2+3*3+3)
RANK=lower_rank(31,FAMILY)
assert RANK==4


def divide(top,bot):
    assert len(top)==len(bot)==31
    return [a/b for a,b in zip(top,bot)]


def precise(top,bot):
    """Keep ratios as fractions of recorded integer ticks until the last division."""
    return [Fraction(a,b) for a,b in zip(ticks(top),ticks(bot),strict=True)]


def stable(x,y):
    a=float(median(precise(x,y)))
    b=median(m-n for m,n in zip(x,y))
    return int(1/1.05<=a<=1.05 or abs(b)<2)


def reportable(z):
    a=sorted(map(float,z))
    return dict(ratio=a[15],lo=a[10],hi=a[20],lower=a[RANK-1],upper=a[-RANK])


def block(c,phase,values):
    decision=plan(c)
    pr=special=1
    steps={}
    rows=[]
    for order in ORDERS:
        q={a:values[order+"_"+a] for a in ("old","aa","new",*SPECIAL)}
        pr&=stable(q["aa"],q["old"])
        special&=stable(q[decision["chosen"]],q["new"])
        for ref in ("old","aa"):
            for a in ("new",*SPECIAL):
                y=precise(q[a],q[ref])
                rows.append(dict(order=order,test="version",arm=a,base=ref,
                                 old_us=median(q[ref]),new_us=median(q[a]),**reportable(y)))
        v={a:precise(q[decision["chosen"]],q[decision[a]]) for a in TESTS}
        if len(set(decision.values()))==4:
            # block effect at the new capacity divided by its effect at capacity five
            v["factorial"]=divide(v["block"],precise(q[decision["capacity"]],q[decision["both"]]))
        steps[order]=v
    for key in steps["rise"]:
        for name in (*ORDERS,"interaction"):
            z=(divide(steps["rise"][key],steps["fall"][key]) if name=="interaction"
               else steps[name][key])
            rows.append(dict(order=name,test="contrast",arm=key,base="paired",
                             old_us=None,new_us=None,**reportable(z)))
    assert len(rows) in (37,40)
    for t in rows:
        yield dict(index=c["index"],run=c["run"],phase=phase,aa=pr,matched=special,**t)


def bounds(runs,kind):
    grid={(t["run"],t["base"]):t for t in runs}
    bases=("old","aa") if kind=="version" else ("paired",)
    assert len(runs)==len(grid)==3*len(bases)
    held=[grid[i,a] for i in (1,2) for a in bases]
    primary=[grid[i,bases[0]] for i in (1,2)]
    ok=all(t["aa"] and t["matched"] for t in held)
    point={k:mean(t[k] for t in primary) for k in ("ratio","old_us","new_us") if primary[0][k] is not None}
    u={k:(min if k in ("lo","lower") else max)(t[k] for t in held) for k in ("lo","hi","lower","upper")}
    ordinary=label(kind,ok,u["lo"],u["hi"])
    strict=label(kind,ok,u["lower"],u["upper"])
    assert strict in ("other","unresolved") or strict==ordinary
    return dict(stable=int(ok),**point,**u,label=ordinary,strict=strict,
                screen=grid[0,bases[0]]["ratio"])


def summarize(meta,timings):
    sections=by(meta,("index",))
    data=by(timings,("index","phase"))
    vs,cs,paths=[],[],[]
    for c in settings():
        i=c["index"]
        plan_=plan(c)
        jobs=sections[i,]
        assert len(jobs)==3 and {j["run"] for j in jobs}=={0,1,2}
        valid=int(all(t["valid"] for t in jobs))
        assert len({j["rise"] for j in jobs})==len({j["fall"] for j in jobs})==3
        for phase in PREP:
            key=dict(**c,phase=phase,valid=valid)
            if not valid:
                paths.append(key)
                continue
            rows=data[i,phase]
            aa=int(all(t["aa"] for t in rows if t["run"]))
            matched=int(all(t["matched"] for t in rows if t["run"]))
            mark=dict(**key,**plan_,aa=aa,matched=matched,stable=aa*matched)
            labels={}
            for (test,arm,order),x in sorted(by(rows,("test","arm","order")).items()):
                score=bounds(x,test)
                assert score["stable"]==mark["stable"]
                item=dict(**key,arm=arm,order=order,**score)
                if test=="version":
                    vs.append(item)
                    labels[arm,order]=item
                else:
                    cs.append(item)
            assert len(labels)==14
            for f,a in dict(native="new",**plan_).items():
                mark[f+"_changed"]=int(f in TESTS and a!=plan_["chosen"])
                for order in ORDERS:
                    z=labels[a,order]
                    for k in ("label","strict","ratio"):
                        mark[f+"_"+order+"_"+k]=z[k]
                for old,new in (("label","flip"),("strict","strict_flip")):
                    observed={labels[a,which][old] for which in ORDERS}
                    mark[f+"_"+new]=int(observed=={"loss","gain"})
                    mark[f+"_"+new+"_loss"]=int("loss" in observed)
            paths.append(mark)
    return vs,cs,paths


def totals(q):
    for mode in PREP:
        for group in ("known","other","all"):
            z=[t for t in q if t["phase"]==mode and
               (group=="all" or bool(t["known"])==(group=="known"))]
            ready=[t for t in z if t["valid"] and t["stable"]]
            for arm in ("native","chosen",*TESTS):
                different=[t for t in ready if t[arm+"_changed"]]
                cells={}
                for prefix in ("","strict_"):
                    tag=prefix+"flip"
                    def has(x):
                        return x[arm+"_"+tag]
                    known=[x for x in different if x["native_"+tag]]
                    cells.update({prefix+k:v for k,v in dict(flip=sum(map(has,ready)),
                        any_loss=sum(t[arm+"_"+tag+"_loss"] for t in ready),
                        source=len(known),remain=sum(map(has,known)),
                        behind=sum(t[arm+"_"+tag+"_loss"] for t in known),
                        introduced=sum(has(x) for x in different if not x["native_"+tag])).items()})
                yield dict(phase=mode,subset=group,arm=arm,planned=len(z),valid=sum(t["valid"] for t in z),
                           stable=len(ready),different=len(different),**cells)


def main(root=RESULTS,dest=ROOT):
    build=validate_manifest(root)
    records=[]
    times=[]
    for r in range(3):
        for c,S in job(r,root/"topk_switch",build):
            records.append(c)
            for mode,values in S.items():
                times.extend(block(c,mode,values))
    assert len(records)==144
    vs,cs,paths=summarize(records,times)
    for title,table in dict(checks=records,times=times,versions=vs,contrasts=cs,
                            paths=paths,totals=list(totals(paths))).items():
        write_csv(dest/f"topk_switch_{title}.csv",table)
    print(len(vs),"versions",len(cs),"contrasts",Counter(t.get("native_flip") for t in paths))


if __name__=="__main__":
    main()
