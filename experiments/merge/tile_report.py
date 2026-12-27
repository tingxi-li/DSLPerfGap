"""Replay static and dynamic checks of the RMSNorm tile controls."""
from statistics import median

import numpy as np

from .build import RESULTS
from .graph_report import ROOT, by
from .group_report import reduce_processes
from .stats import data, interval, pair, write_csv
from .tile_grid import API, DIMS, VERSIONS, compare_to, grid, names


def interaction(z):
    """Tile effect with information removed, divided by tile effect with it retained."""
    raw=np.multiply(z["largexyn"],z["small"])/np.multiply(z["large"],z["smallxyn"])
    r,l,h=interval(raw)
    return dict(ratio=r,lo=l,hi=h)


def verify_arms(n,center,table):
    offset=n-center
    assert table.keys()==names(offset).keys()
    for arm,(d,omit) in names(offset).items():
        meta=table[arm]
        assert (meta["omit"],meta["block"],meta["warps"])==(omit,d*center,4)
        assert meta["facts"]==("".join(x for x in "yxn" if x not in omit) if n%16==0 else "")
        if n%16 and omit:
            assert meta["cubin"]==table[arm[:-3]]["cubin"]


def records(raw,trial,short=False):
    assert raw[1]["smoke"]==short and raw[1]["revision"]["pr"]=="2308"
    groups=by([r for r in raw if "offset" in r],DIMS)
    assert set(groups)=={(m,c,d,c+d) for m,c,d in grid(short)}
    for key,items in groups.items():
        m,center,d,n=key
        arms={*API,*names(d)}
        assert all(x["run"]==trial and x["pr"]==2308 for x in items)
        assert sorted(x["arm"] for x in items if x["kind"]=="setup")==sorted(arms)
        launch,=[x for x in items if x["kind"]=="launches"]
        verify_arms(n,center,launch["info"])
        default=launch["info"]["large" if d>0 else "small"]
        assert launch["api_parent"]==default["cubin"]
        checks=[x for x in items if x["kind"]=="check"]
        assert [x["stage"] for x in checks]==["pre","post"]
        assert all(x["checks"].keys()==arms for x in checks)
        ok={arm:int(all(x["checks"][arm][k]["passed"] for k in ("pair","ref") for x in checks))
            for arm in sorted(arms)}
        exact={arm:int(all(x["checks"][arm]["pair"]["exact"] for x in checks)) for arm in arms}
        rows=[x for x in items if x["kind"]=="time"]
        assert sorted(x["prep"] for x in rows)==sorted(VERSIONS)
        for x in rows:
            z=x["samples"]
            assert z.keys()==arms and all(len(r)==31 for r in z.values()) and len(x["order"])==31
            assert all(sorted(aa)==sorted(arms) for aa in x["order"])
            keys=dict(**dict(zip(DIMS,key)),run=trial,prep=x["prep"])
            for a,b in compare_to(d):
                yield dict(**keys,baseline=a,arm=b,valid=min(ok[a],ok[b]),
                           parent_exact=min(exact[a],exact[b]),**pair(z[a],z[b]))
            if d<=0:
                blk=("small","large","smallxyn","largexyn")
                yield dict(**keys,baseline="no interaction",arm="interaction",
                           valid=min(ok[k] for k in blk),parent_exact=min(exact[k] for k in blk),
                           **interaction(z))
        entry=dict(**dict(zip(DIMS,key)),run=trial)
        for k,t in {**launch["info"],"old":default,"aa":default,"new":launch["new"]}.items():
            yield dict(**entry,arm=k,valid=ok[k],parent_exact=exact[k],**t)


def transitions(runs,meta):
    """Across-shape comparisons of marginal medians. No cross-shape pairing."""
    ctr={(r["m"],r["center"],r["run"],r["offset"],r["arm"]):r for r in meta}
    for (m,c,run,prep),g in by(runs,("m","center","run","prep")).items():
        val={(x["offset"],x["baseline"],x["arm"]):x for x in g}
        a=val[0,"old","new"]
        u=val[0,"old","small"]
        j=val[0,"small","large"]
        v=val[0,"small","smallxyn"]
        w=val[0,"large","largexyn"]
        parent=ctr[m,c,run,0,"old"]
        for off in (-16,-1,1,16):
            b=val[off,"old","new"]
            role=("large" if off>0 else "small")+("" if (c+off)%16==0 else "xyn")
            chosen=ctr[m,c,run,0,role]
            other=ctr[m,c,run,off,"old"]
            time={"small":u["new_us"],"large":j["new_us"],"smallxyn":v["new_us"],
                  "largexyn":w["new_us"]}[role]
            desc=(a,u,j,v,w,b)
            yield dict(m=m,center=c,offset=off,run=run,prep=prep,target=role,
                       valid=min(k["valid"] for k in desc),
                       same_cubin=int(other["cubin"]==chosen["cubin"]),
                       same_sass=int(other["sass"]==chosen["sass"]),
                       old_us=a["old_us"],new_us=a["new_us"],same_input_us=time,
                       parent_other=b["old_us"],merged_other=b["new_us"],
                       old_jump=b["old_us"]/a["old_us"],new_jump=b["new_us"]/a["new_us"],
                       modeled=time/u["new_us"],residual=b["old_us"]/time,
                       old_stack=parent["stack"],other_stack=other["stack"],
                       old_spills=parent["spills"],other_spills=other["spills"])


def main():
    meta,runs=[],[]
    for trial in (0,1,2):
        for item in records(data(RESULTS/"tile"/f"grid-{trial}.jsonl.gz"),trial):
            (runs if "baseline" in item else meta).append(item)
    summary=list(reduce_processes(runs,(*DIMS,"prep","baseline","arm")))
    changes=list(transitions(runs,meta))
    assert len(changes)==2*4*4*3*2
    write_csv(ROOT/"tile_static.csv",meta)
    write_csv(ROOT/"tile_runs.csv",runs)
    write_csv(ROOT/"tile_summary.csv",summary)
    write_csv(ROOT/"tile_transitions.csv",changes)
    print("timed contrasts",len(runs),"invalid",sum(not x["valid"] for x in runs))
    for key,g in sorted(by([r for r in changes if r["offset"]==1 and r["prep"]=="evict"],
                            ("m","center")).items()):
        print(key,*(round(median(v[k] for v in g),3) for k in ("old_jump","new_jump","modeled","residual")),
              sum(v["same_cubin"] for v in g))


if __name__=="__main__":
    main()
