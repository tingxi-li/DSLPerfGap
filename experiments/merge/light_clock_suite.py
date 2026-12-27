"""Validate complete untimed controls before measuring any launch paths."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from itertools import groupby
import json
from pathlib import Path
from random import Random
import subprocess
import sys

from .audit import source
from .light_clock_design import (DIRECT,ARMS,PRS,CYCLES,BLOCKS,ROOT,DRY,READOUTS,inputs,order,plan,seed)
from .light_decisions import enough
from .light_frame import MANIFEST,read
from .stats import data,flatten_hw


def setup(t,p,q):
    by=t["nodes"]
    assert set(by)==set(DIRECT)
    for arm,seq in by.items():
        # Parent torch.max may also initialize a reduction buffer.
        assert seq and all((x["kind"]==0 and x["status"]==0) or
                           (x["kind"]==2 and arm in ("old","aa") and p==1675) for x in seq)
        if arm in ("old","aa"):
            assert sum(x["kind"]==0 for x in seq)==(3 if p==1675 else 4)
    def comparable(k):
        return sorted(json.dumps(x,sort_keys=True) for x in by[k])
    assert comparable("new")==comparable("pool")==comparable("bound")
    assert comparable("old")==comparable("aa")
    d=t["binding"]
    assert d["match"] and len(by["new"])==len(d["calls"])==2
    assert len(d["args"])==(2 if p==1675 else 1)
    b,v=q["rows"],q["vocab"]
    n=(v+255)//256 if p==1675 else (v+2047)//2048
    expected=([[n,(b+7)//8,1],[b,1,1]] if p==1675 else [[b,n,1],[b,1,1]])
    assert [z["grid"] for z in d["calls"]]==expected
    assert sorted(x["grid"] for x in by["new"])==sorted(expected)
    assert all(x["block"]==[128,1,1] for x in by["new"])
    assert all(x["shape"]==[b,v] for x in d["args"])
    assert [x["shape"] for x in d["buffers"]]==[[b,n]]*(2 if p==1675 else 3)+[[b],[b]]
    assert all(x["alignment"]==0 for x in d["buffers"])
    names=([0,1,2,3],[2,3,4,5]) if p==1675 else ([0,1,2,3],[1,2,3,4,5])
    for item,slots in zip(d["calls"],names,strict=True):
        assert [x["slot"] for x in item["fields"] if isinstance(x,dict)]==slots


def verify(t,p):
    assert t["kind"]=="check" and set(t["arms"])==set(ARMS)
    ok=t["intact"]
    for v in t["arms"].values():
        if p==1675:
            assert v["valid"]==(all(v["exact"]) and v["alias"])
        elif v["valid"]:
            assert v["ids"] and 0<=v["logprob_error"]
        ok=ok and v["valid"] and v["finite"]
    assert t["valid"]==ok
    return ok


def timing(t,p,r,i):
    assert t["kind"]=="time" and t["cycles"]==CYCLES and t["blocks"]==BLOCKS
    assert t["order"]==[[list(q) for q in group] for group in order(p,r,i)]
    assert t["wall_s"]>0 and set(t["samples"])==set(READOUTS)
    assert set(t["pending"])==set(ARMS)
    for v in t["pending"].values():
        assert len(v)==BLOCKS and all(type(x) is bool for x in v)
    for q in t["samples"].values():
        assert set(q)==set(ARMS)
        for values in q.values():
            enough(values)
    for main,part in (("wall","return"),("write","write_return")):
        for a in ARMS:
            assert all(x>y for x,y in zip(t["samples"][main][a],t["samples"][part][a],strict=True))


def checked(folder,p,r):
    q=data(folder/f"{p}-{r}.jsonl.gz")
    assert q[0]["seed"]==seed(p,r) and all(source(k,v) for k,v in q[0]["digest"].items())
    assert all(x["other"]==0 for x in flatten_hw(q))
    cfg=q[1]
    assert cfg["sources"]==[t for t in read(MANIFEST) if int(t["pr"])==p]
    assert cfg["scratch"]==256*1024**2 and cfg["inputs"]==inputs(p,r)
    assert (cfg["pr"],cfg["run"],cfg["smoke"])==(p,r,r==3)
    menu=plan(p,r)
    assert cfg["indices"]==[x["index"] for x in menu]
    assert q[-2]["kind"]=="complete"
    rows=[]
    failures=[]
    for j,((pos,group),case) in enumerate(zip(groupby(q[2:-2],key=lambda x:x["pos"]),menu,strict=True)):
        block=list(group)
        i=case["index"]
        assert pos==j and all((x["pr"],x["run"],x["index"])==(p,r,i) for x in block)
        assert block[0]["kind"]=="open" and block[0]["case"]==case and block[1]["kind"]=="setup"
        setup(block[1],p,json.loads(case["params"]))
        start=verify(block[2],p)
        assert block[2]["stage"]=="before" and block[-1]["kind"]=="close" and block[-1]["seconds"]>0
        if start:
            assert len(block)==(5 if r==3 else 6)
            assert block[-2]["stage"]==("changed" if r==3 else "after")
            good=verify(block[-2],p)
            if r!=3:
                timing(block[3],p,r,i)
        else:
            assert len(block)==4
            good=False
        assert good==block[-1]["valid"]
        if not good:
            failures.append(i)
        rows.append(block)
    assert failures==q[-2]["failures"]
    return rows,failures


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--preflight",type=Path,default=DRY)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--pr",type=int,nargs="+",choices=PRS,default=PRS)
    parser.add_argument("--run",type=int,nargs="+",choices=range(3),default=(0,1,2))
    opt=parser.parse_args()
    assert opt.preflight.resolve()!=opt.out.resolve()
    target=opt.preflight if opt.smoke else opt.out
    failures=[]
    for r in ((3,) if opt.smoke else opt.run):
        work=list(opt.pr)
        Random(10891+r).shuffle(work)
        for p in work:
            print("BEGIN",p,r,now(),flush=True)
            try:
                if not opt.smoke:
                    _,bad=checked(opt.preflight,p,3)
                    assert not bad
                if not (target/f"{p}-{r}.jsonl.gz").exists():
                    subprocess.run([sys.executable,"-u","-m","experiments.merge.light_clock","--pr",str(p),
                                    "--run",str(r),"--out",str(target)],check=True)
                _,bad=checked(target,p,r)
                if opt.smoke and bad:
                    failures.append((p,r))
                print("END",p,r,now(),"invalid",bad,flush=True)
            except Exception as exc:
                print("ERROR",p,r,repr(exc),flush=True)
                failures.append((p,r))
    if failures:
        raise RuntimeError(failures)


if __name__=="__main__":
    main()
