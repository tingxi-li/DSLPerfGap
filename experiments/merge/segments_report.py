"""Estimate measured changes and same-input controls from complete randomized blocks."""
from collections import Counter
from fractions import Fraction as Q

from .bags_report import compare,summarize,stable,turn
from .build import RESULTS
from .graph_report import ROOT,by
from .light_decisions import enough
from .segments_design import (DRY,PHASES,arms,phases,verify)
from .segments_suite import checked
from .stats import lower_rank,write_csv

BOUND=180000
assert lower_rank(31,BOUND)==3
TESTS={"change":(("old","aa"),"new"),"alone":(("old","aa"),"one"),"parallel":(("one",),"two"),
       "revised":(("old","aa"),"skip"),"avoid":(("new",),"skip")}
STATUS=("loss","gain","inside","open","unstable")


def effects(data,t,s,u=None):
    # All are local operator measurements including synchronized submission.
    def row(i,r):
        return data[i["index"],s,r]
    v=[row(t,r) for r in range(3)]
    drift=[stable(x,"write") for x in v]
    if u is not None:
        w=[row(u,r) for r in range(3)]
        drift=[d and stable(x,"write") for d,x in zip(drift,w,strict=True)]
        for a in arms(t,s):
            if a=="aa":
                continue
            refs=("old","aa") if a=="old" else (a,)
            controls=[[compare(x[ref],y[ref]) for ref in refs] for x,y in zip(v,w,strict=True)]
            yield dict(test=a,**summarize(controls,drift,"write"))
        change=[[compare(x[a],x["new"],y[a],y["new"]) for a in ("old","aa")] for x,y in zip(v,w,strict=True)]
        yield dict(test="interaction",**summarize(change,drift,"write"))
        return
    for k,(refs,a) in TESTS.items():
        if a not in v[0]:
            continue
        estimates=[[compare(x[ref],x[a]) for ref in refs] for x in v]
        yield dict(test=k,**summarize(estimates,drift,"write"))


def report(records,info,data):
    grid,edges=verify()
    values=[]
    cells=[]
    localized={}
    comparisons=[]
    matched=[]
    for t in grid:
        i=t["index"]
        x=info[i,0]
        assert all(info[i,r]["histogram"]==x["histogram"] for r in (1,2,3))
        if t["family"]=="test":
            assert all(info[i,r]==x for r in (1,2,3))
        elif t["family"]!="lists":
            assert len({info[i,r]["data"] for r in range(4)})==4
        for s in phases(t):
            pending=list(effects(data,t,s))
            values.extend(dict(index=i,phase=s,**v) for v in pending)
            u={v["test"]:v for v in pending}
            out=dict(**t,phase=s,valid=1,empty=x["empty"],peak=x["peak"])
            out.update({k:v for k,v in u["change"].items() if k!="test"})
            for k,v in u.items():
                if k!="change":
                    out.update({k+"_"+z:v[z] for z in ("label","joint_label","ratio","gap","plus2","joint_plus2")})
            for r in range(3):
                h=data[i,s,r]
                aa=compare(h["old"],h["aa"])
                out[f"aa{r}"],out[f"aagap{r}"]=aa["ratio"],aa["gap"]
            cells.append(out)
            localized[i,s]=out
    for idx,e in enumerate(edges):
        i,j=e["source"],e["target"]
        a,b=grid[i],grid[j]
        for s in phases(e):
            assert arms(a,s)==arms(b,s)
            q=list(effects(data,a,s,b))
            comparisons.extend(dict(edge=idx,phase=s,**e,**v) for v in q)
            paths={v["test"]:v for v in q}
            paths.update(source=localized[i,s],target=localized[j,s])
            out=dict(edge=idx,phase=s,**e,base=a["base"],policy=a["policy"])
            for name,v in paths.items():
                out.update({name+"_"+k:v[k] for k in ("label","joint_label","ratio","gap","plus2")})
            for tag in ("","joint_"):
                key=tag+"label"
                labels={k:v[key] for k,v in paths.items()}
                out.update({tag+k:v for k,v in turn(labels["source"],labels["target"]).items()})
                for arm in ("new","interaction"):
                    for mark in ("gain","loss"):
                        out[tag+arm+"_"+mark]=int(labels[arm]==mark)
                fixed=all(labels.get(a)=="inside" for a in ("one","two"))
                out[tag+"fixed"]=int(fixed)
                out[tag+"resolved"]=int(fixed and labels["new"] in ("gain","loss"))
            out["has_fixed"]=int("one" in paths)
            matched.append(out)
    assert len(cells)==1145 and len(matched)==906
    counts=[]
    for (f,s,d),g in by(cells,("family","phase","dtype")).items():
        q=dict(family=f,phase=s,dtype=d,n=len(g),splits=sum(t["y"]>1 for t in g))
        for tag in ("","joint_"):
            total=Counter(x[tag+"label"] for x in g)
            for key in STATUS:
                q[tag+key]=total[key]
            q[tag+"plus2"]=sum(t[tag+"plus2"] for t in g)
        counts.append(q)
    summary=[]
    for keys,g in by(matched,("category","phase","switch","dtype")).items():
        k,s,b,d=keys
        q=dict(category=k,phase=s,switch=b,dtype=d,n=len(g),controls=sum(t["has_fixed"] for t in g))
        for tag in ("","joint_"):
            for k in ("from_loss","to_loss","from_gain","to_gain","gain_loss","loss_gain","both_loss",
                      "new_loss","new_gain","interaction_loss","interaction_gain","fixed","resolved"):
                q[tag+k]=sum(x[tag+k] for x in g)
        summary.append(q)
    # Even two baselines for every primitive contrast fit the sensitivity budget.
    assert 2*(len(values)+len(comparisons))*8<=BOUND
    return dict(records=records,cells=cells,effects=values,counts=counts,pairs=matched,contrasts=comparisons,summary=summary)


def observe(root):
    jobs=[]
    meta={}
    samples={}
    for r in (3,0,1,2):
        rows,bad=checked(DRY if r==3 else root/"segments",r,root)
        assert not bad,bad
        for z in rows:
            g=z[0]["cases"]
            tm={v["phase"]:v for v in z if v["kind"]=="time"}
            jobs.append(dict(group=g[0]["group"],pos=z[0]["pos"],run=r,cases=len(g),graphs=len(z[2]["graphs"]),
                             validations=sum(len(v["checks"]) for v in z if v["kind"]=="check"),valid=int(z[-1]["valid"]),
                             samples=31*sum(len(v["samples"]) for v in tm.values()),wall_s=sum(v["wall_s"] for v in tm.values()),
                             seconds=z[-1]["seconds"]))
            for t in g:
                i=t["index"]
                meta[i,r]=z[1]["items"][str(i)]
                if r!=3:
                    for s in phases(t):
                        samples[i,s,r]={a:enough(tm[s]["samples"][f"{i}:{a}"]) for a in arms(t,s)}
    assert len(jobs)==340 and sum(x["samples"] for x in jobs)==5109*31*3
    assert len(meta)==459*4 and len(samples)==1145*3
    return jobs,meta,samples


def main(root=RESULTS,dest=ROOT):
    tables=report(*observe(root))
    for key,records in tables.items():
        write_csv(dest/("segments_"+key+".csv"),[{k:float(v) if isinstance(v,Q) else v for k,v in t.items()} for t in records])
        print(key,len(records))
    for phase in PHASES:
        g=[x for x in tables["cells"] if x["phase"]==phase]
        print("segment",phase,Counter(x["label"] for x in g))


if __name__=="__main__":
    main()
