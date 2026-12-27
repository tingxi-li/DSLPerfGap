"""Dry-run gates and raw-log reader for a matched comparison of three-input strategies."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from itertools import groupby
from pathlib import Path
from random import Random
import subprocess
import sys

from .audit import source
from .build import HERE,RESULTS
from .design import read
from .light_frame import MANIFEST as LIGHT
from .neighbors_report import MANIFEST,launches,pair,ticks
from .stats import data,flatten_hw
from .triplets_design import PANEL,base,light,verify,schedule,input_seed,launch_seed

OUT=RESULTS/"triplets"
DRY=HERE/"attempts/triplets_preflight"


def stages(f,dry):
    if f=="light":
        return ("initial","before_graph","before_packed","after_graph","after_packed","after_eager")
    first=("initial","capture" if f in ("K","L") else "captured")
    return first if dry and f in ("J","FW") else (*first,"graph","direct")


def header(v,p,r,root):
    env,cfg=v[:2]
    f=base.FRAME.get(p,"light")
    assert env["seed"]==launch_seed(p,r) and all(source(k,d) for k,d in env["digest"].items())
    assert (cfg["kind"],cfg["frame"],cfg["panel"])==("configuration",f,PANEL[p])
    assert (cfg["pr"],cfg["run"],cfg["smoke"])==(p,r,r==3)
    assert cfg["input_seed"]==input_seed(p,r) and cfg["phase"]==("direct" if f=="I" else "graph")
    assert all(x["other"]==0 for x in flatten_hw(v))
    assert all(x["s"]<=y["s"] for x,y in zip(v,v[1:]))
    if f=="light":
        assert cfg["sources"]==[t for t in read(LIGHT) if int(t["pr"])==p]
    else:
        history=[t for t in read(root/(MANIFEST[f]+".csv")) if int(t["pr"])==p]
        meta=cfg["builds"]
        if f=="I":
            meta=[{k:str(x) for k,x in meta[t["side"]].items()} for t in history]
        assert len(history)==2 and meta==history
    return f,cfg


def observation(seq,t,r,f,phase,seed):
    p=t["pr"]
    assert seq[0]["kind"]=="open_input" and seq[0]["q"]==base.encode(t)
    assert seq[-1]["kind"]=="close_input" and seq[-1]["cost"]>0
    assert not any(x["kind"]=="published" for x in seq)
    ok=seq[-1]["ok"]
    checks=[x for x in seq if x["kind"]=="check"]
    times=[x for x in seq if x["kind"]=="time"]
    reports=[x for x in seq if x["kind"] in ("check","reference","finish","invalid")]
    assert reports and ok==all(t.get("valid",False) for t in reports)
    if r==3:
        assert not times
    point=dict(pr=p,index=t["index"],phase=phase,run=r,pos=seq[0]["pos"],primary=1,
               valid=int(ok),checks=len(checks),cost=seq[-1]["cost"])
    if not ok:
        return point
    assert Counter(x["stage"] for x in checks)==Counter(stages(f,r==3))
    assert all(x["intact"] and x.get("guards",True) for x in checks)
    if f=="light":
        assert all(set(x["tests"])=={"old","new","aa"} and all(v["valid"] for v in x["tests"].values())
                   for x in checks)
    if f=="FW":
        assert all(z["valid"] for x in checks for z in x["quality"].values())
    if f=="L":
        assert all(all(x["exact"].values()) for x in checks)
    if f in ("K","L"):
        c,=[x for x in seq if x["kind"]=="case"]
        assert c["draw"]==seed and base.encode(c["params"])==base.encode(t)
    setup,=[x for x in seq if x["kind"]=="setup"]
    arms={"old","aa","new"}
    if t.get("control"):
        arms.add(t["control"])
    nodes=setup["nodes"]
    assert set(nodes)==arms and launches(nodes["old"],4)==launches(nodes["aa"],4)
    if f=="light":
        assert setup["pack"]==light.PACK[p]
        assert all(setup["packed"][arm]==light.PACK[p]*len(v) for arm,v in nodes.items())
    for side in ("old","new"):
        for label,k in (("names",1),("block",3),("grid",4)):
            point[side+"_"+label]=launches(nodes[side],k)
    if r==3:
        return point
    order=light.DIRECTIONS if f=="light" else ("graph","direct")
    assert sorted(u["phase"] for u in times)==sorted(order)
    for t in times:
        assert t["inner"]==1 and t["wall_s"]>0 and set(t["samples"])==arms
        assert t["prep"]==dict(packed="repeat",eager="sync").get(t["phase"],"evict")
        assert t.get("pack",1)==(light.PACK[p] if t["phase"]=="packed" else 1)
        assert len(t["order"])==31 and all(sorted(o)==sorted(arms) for o in t["order"])
        z={k:ticks(a) for k,a in t["samples"].items()}
        if t["phase"]!=phase:
            continue
        duplicate=pair(z["old"],z["aa"])
        valid=int(20/21<=duplicate["ratio"]<=1.05 or abs(duplicate["delta"])<2)
        point.update(aa_ok=valid,control_ratio=duplicate["ratio"],control_delta=duplicate["delta"],wall=t["wall_s"])
        for side in ("old","aa"):
            point.update({side+"_"+k:v for k,v in pair(z[side],z["new"]).items()})
    assert "old_ratio" in point
    return point


def checked(folder,p,r,root=RESULTS):
    raw=data(folder/f"{p}-{r}.jsonl.gz")
    f,cfg=header(raw,p,r,root)
    tasks=schedule(p,r)
    assert cfg["indices"]==[t["index"] for t in tasks]
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(tasks)==cfg["n"]
    batches=groupby(raw[2:-2],lambda v:v["pos"])
    invalid=[]
    for pos,(t,(j,events)) in enumerate(zip(tasks,batches,strict=True)):
        seq=list(events)
        assert pos==j and all((x["run"],x["pr"],x["index"])==(r,p,t["index"]) for x in seq)
        item=observation(seq,t,r,f,cfg["phase"],cfg["input_seed"])
        if not item["valid"]:
            invalid.append(t["index"])
        yield item
    assert raw[-2]["failures"]==invalid


def invalid(folder,p,r):
    return [v["index"] for v in checked(folder,p,r) if not v["valid"]]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,nargs="+",choices=PANEL,default=tuple(PANEL))
    parser.add_argument("--run",type=int,nargs="+",choices=(0,1,2),default=(0,1,2))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--preflight",type=Path,default=DRY)
    a=parser.parse_args()
    verify()
    assert a.out.resolve()!=a.preflight.resolve()
    if not a.smoke:
        for p in PANEL:
            assert not invalid(a.preflight,p,3),p
    dest=a.preflight if a.smoke else a.out
    problems=[]
    for r in ((3,) if a.smoke else a.run):
        pending=list(a.pr)
        Random(98454501+17231*r).shuffle(pending)
        for p in pending:
            print("BEGIN",p,r,now(),flush=True)
            try:
                if not (dest/f"{p}-{r}.jsonl.gz").is_file():
                    subprocess.run([sys.executable,"-u","-m","experiments.merge.triplets",
                                    "--pr",str(p),"--run",str(r),"--out",str(dest)],check=True)
                bad=invalid(dest,p,r)
                if a.smoke and bad:
                    problems.append((p,r,bad))
                print("END",p,r,now(),"invalid",bad,flush=True)
            except Exception as exc:
                print("ERROR",p,r,now(),repr(exc),flush=True)
                problems.append((p,r,repr(exc)))
    if problems:
        raise RuntimeError(problems)


if __name__=="__main__":
    main()
