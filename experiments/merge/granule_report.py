"""Validate controlled short-launch timing. All outputs use microseconds per call."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import prod
from pathlib import Path
from statistics import median

import numpy as np

from .build import RESULTS
from .design import read
from .graph_report import by,ROOT
from .granule_build import ARMS,MANIFEST,PRIOR
from .granule_design import MODES,ROTATION,seed,draws,schedule,state,verify
from .stats import pair,bound,data,write_csv

CONTRASTS={4012:(("old","dense"),("old","zero_dense"),("dense","zero_dense"),
                 ("zero_dense","new"),("new","dense")),
           4989:(("old","w1"),("old","w4"),("new","w1"),("new","w4"),("w1","w4"))}


def builds(root):
    submitted=[dict(pr=x["pr"],arm=x["side"],arch=x["arch"],compiled=x["compiled"],
               source=x["source"],command=x["command"],base=x["source"])
               for x in read(root/PRIOR) if int(x["pr"]) in ARMS]
    controls=read(root/MANIFEST)
    assert len(controls)==len(submitted)==4
    for z in controls:
        e,=[x for x in submitted if x["pr"]==z["pr"] and x["arm"]=="new"]
        assert z["base"]==e["source"]!=z["source"]
        assert e["arch"]==z["arch"] and e["command"]==z["command"]
    items=submitted+controls
    assert len({(int(z["pr"]),z["arm"]) for z in items})==8
    assert len({z["source"] for z in items})==8
    return items


def expected(p,arm):
    if p["pr"]==4012:
        insert=p["off"]==0 and arm in ("new","zero_dense")
        sparse=p["off"]==0 and arm=="new"
        logical=p["n"] if sparse else p["total"]
        return insert,1,(logical+255)//256
    coarsening={"old":1,"aa":1,"new":16,"w1":1,"w4":4}[arm]
    step=256*coarsening
    return False,coarsening,(p["total"]+step-1)//step


def validate_graphs(commands,p,sig):
    pr=p["pr"]
    assert sorted(commands)==sorted(MODES)
    for mode,arm_nodes in commands.items():
        _,reps,_=MODES[mode]
        assert sorted(arm_nodes)==sorted(ARMS[pr])
        assert arm_nodes["old"]==arm_nodes["aa"]
        for arm,seq in arm_nodes.items():
            init,k,blocks=expected(p,arm)
            assert all(e["count"]==reps for e in seq)
            assert sorted(z["kind"] for z in seq)==([0,2] if init else [0])
            kernel,=[z for z in seq if not z["kind"]]
            assert kernel["status"]==0 and kernel["kernel"]
            assert kernel["grid"]==[blocks,1,1] and kernel["block"]==[256,1,1]
            if pr==4012:
                assert ("OneHotWithZero" in kernel["kernel"])==(arm=="new" and p["off"]==0)
            else:
                assert "GatherElements" in kernel["kernel"]
            clean={key:value for key,value in kernel.items() if key!="count"}
            assert clean==sig.setdefault(arm,clean)
            yield dict(mode=mode,arm=arm,calls=reps,work=k,blocks=blocks,
                       memset=int(init),symbol=kernel["kernel"])


def validate_inputs(log):
    for (r,token),g in by(log,("run","token")).items():
        assert len(set(x["seed"] for x in g))==len(set(x["data"] for x in g))==1
        if g[0]["src"]=="shape":
            assert len(g)==4
            for axis in (0,1):
                t=[x for x in g if x["axis"]==axis]
                assert sorted(x["index_bytes"] for x in t)==[4,8]
                assert len(set(x["ids"] for x in t))==len(set(x["out_hash"] for x in t))==1
            if g[0]["dist"]=="joint":
                assert len(set(x["ids"] for x in g))==1
            else:
                assert all(x["data"]==x["out_hash"] for x in g)
        elif g[0]["src"]=="depth":
            assert len(g)==4
        else:
            assert len(g)==1


def parse(root,path,r,grid,log,checks,nodes,smoke=False):
    rows=data(path)
    assert rows[0]["seed"]==seed(r)
    assert rows[1]["builds"]==builds(root)
    assert rows[1]["slots"]==ROTATION and rows[1]["modes"]=={k:list(v) for k,v in MODES.items()}
    assert rows[1]["smoke"]==smoke
    assert rows[-2]["kind"]=="complete" and rows[-2]["count"]==len(grid)
    groups=by(rows[2:-2],("index",))
    assert len(groups)==len(grid)
    for pos,(((idx,),g),p) in enumerate(zip(groups.items(),schedule(r),strict=True)):
        assert grid[idx]==state(p)==g[0]["params"]
        pr=p["pr"]
        assert all((z["run"],z["position"],z["pr"])==(r,pos,pr) for z in g)
        arms=ARMS[pr]
        assert g[0]["input_seed"]==draws(r,p)
        hashes=g[0]["prefix"]
        assert all(len(h)==64 for h in [*hashes,g[0]["out"]])
        assert len(hashes)==(2 if pr==4989 else 1)
        assert g[0]["address_count"]==(len(hashes)+len(arms))*ROTATION
        assert g[0]["alignment"]==256 and g[0]["slots"]==ROTATION
        log.append(dict(run=r,position=pos,seed=g[0]["input_seed"],**grid[idx],data=hashes[0],
                        ids=hashes[-1],out_hash=g[0]["out"],elapsed=g[-1]["elapsed"]))
        assert [z["kind"] for z in g[:3]]==["case","check","setup"]
        assert g[-1]["kind"]=="finish"
        common=dict(run=r,index=idx,pr=pr)
        modes=g[2]["modes"]
        assert sorted(modes)==sorted(MODES)
        nodes.extend(dict(**common,**t) for t in validate_graphs(g[2]["commands"],p,{}))
        tests=[z for z in g if z["kind"]=="check"]
        assert [z["stage"] for z in tests]==["initial",*modes]
        for t in tests:
            assert sorted(t["exact"])==sorted(arms)
            n=ROTATION if t["stage"]=="initial" else MODES[t["stage"]][0]
            assert t["distinct"]==n
            assert t["valid"] and t["guards"] and t["intact"] and t["unused"] and all(t["exact"].values())
            checks.append(dict(**common,stage=t["stage"],distinct=n,valid=1,**t["exact"]))
        timed=[z for z in g if z["kind"]=="time"]
        assert [z["phase"] for z in timed]==([] if smoke else modes)
        assert len(g)==len(tests)+len(timed)+3
        for t in timed:
            phase=t["phase"]
            distinct,calls,touch=MODES[phase]
            assert (t["distinct"],t["calls"],t["inner"])==(distinct,calls,1)
            assert t["prep"]==("evict" if touch else None)
            assert len(t["order"])==31 and all(sorted(q)==sorted(arms) for q in t["order"])
            assert sorted(t["samples"])==sorted(arms)
            samples={key:np.array(measurements)/calls for key,measurements in t["samples"].items()}
            assert all(len(v)==31 for v in samples.values())
            old=pair(samples["old"],samples["aa"])
            for left,right in (("old","new"),*CONTRASTS[pr]):
                a,b=samples[left],samples[right]
                yield dict(**common,mode=phase,base=left,arm=right,wall=t["wall_s"],
                           calls=calls,**pair(a,b),strict_lo=bound(b/a,len(grid)*len(MODES)*2),
                           aa=old["ratio"],aa_us=old["delta"],
                           stable=int(1/1.05<=old["ratio"]<=1.05 or abs(old["delta"])<2),
                           ticks_a=len(set(a)),ticks_b=len(set(b)))


def summarize(values):
    keys=("index","pr","mode","base","arm")
    for key,g in sorted(by(values,keys).items()):
        x=dict(zip(keys,key))
        a,b,c=sorted(g,key=lambda v:v["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        lo=min(b["lo"],c["lo"])
        hi=max(b["hi"],c["hi"])
        lower=min(b["delta_lo"],c["delta_lo"])
        threshold=min(b["strict_lo"],c["strict_lo"])
        stable=min(b["stable"],c["stable"])
        x.update(lower=lo,upper=hi,delta_lower=lower,delta_upper=max(b["delta_hi"],c["delta_hi"]),
                 strict_lo=threshold,stable=stable,aa=max(abs(t["aa"]-1) for t in (b,c)),
                 aa_us=max(abs(t["aa_us"]) for t in (b,c)),
                 harm=int(lo>1.2),gain=int(hi<1/1.1),faster=int(hi<1),slower=int(lo>1),
                 robust=int(stable and lo>1.2 and threshold>1.2 and lower>2))
        for k in ("old_us","new_us","ratio","delta"):
            for trial in g:
                x[k+str(trial["run"])]=trial[k]
            x[k]=median(v[k] for v in g)
        yield x


def recover(grid,contrasts):
    for (idx,mode),g in sorted(by(contrasts,("index","mode")).items()):
        results={(x["base"],x["arm"]):x for x in g}
        z=grid[idx]
        alt="dense" if z["pr"]==4012 else "w1"
        additional="zero_dense" if z["pr"]==4012 else "w4"
        pr=results["old","new"]
        intervention=results["new",alt]
        control=results["old",alt]
        x=dict(**z,mode=mode,alternative=alt,secondary=additional,
               **{k:pr[k] for k in ("ratio","delta","harm","gain","robust","lower","upper","stable",
                                     "delta_lower","delta_upper","old_us","new_us","aa","aa_us")},
               control=control["ratio"],control_upper=control["upper"],rescue=intervention["ratio"],
               rescue_upper=intervention["upper"],second=results["old",additional]["ratio"],
               recovered=int(pr["harm"] and control["upper"]<=1.2 and intervention["faster"]),
               created=int(control["harm"] and not pr["harm"]))
        yield x


def main(root=RESULTS,dest=ROOT,smoke=None):
    grid=verify()
    logs,tests,nodes=[],[],[]
    if smoke:
        assert not list(parse(root,smoke,0,grid,logs,tests,nodes,True))
        validate_inputs(logs)
        print("Rehearsed",len(logs),len(tests),len(nodes))
        return
    measured=[v for r in range(3) for v in parse(
        root,root/"granule"/f"group-{r}.jsonl.gz",r,grid,logs,tests,nodes)]
    validate_inputs(logs)
    contrasts=list(summarize(measured))
    records=list(recover(grid,contrasts))
    assert len(records)==len(grid)*len(MODES)
    for name,table in dict(inputs=logs,checks=tests,layouts=nodes,runs=measured,
                          summary=contrasts,cases=records).items():
        write_csv(dest/("granule_"+name+".csv"),table)
    print("Short-signal follow-up",len(grid),"cases",len(records),"comparisons")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    main(smoke=p.parse_args().smoke)
