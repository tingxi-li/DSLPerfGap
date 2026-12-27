"""Untimed and timed interventions for the two public-input unit reversals."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from itertools import groupby
from pathlib import Path
from random import Random
import subprocess
import sys

from .audit import source
from .build import RESULTS,HERE
from .design import read
from .stats import data,flatten_hw
from .unit_dispatch_build import TOP,RMS,TARGETS,validate
from .unit_dispatch_design import order,seed,verify,captured,path,ARMS,PREP,data_seed

ROOT=RESULTS/"unit_dispatch"
DRY=HERE/"attempts/unit_dispatch_preflight"


def good(c,check):
    assert set(check["checks"])==set(ARMS[c["pr"]])
    groups={path(c,a) for a in check["checks"]}
    assert len(check["equal"])==len(ARMS[c["pr"]])-len(groups)
    ok=check["intact"] and check["guards"] and all(check["equal"].values())
    for v in check["checks"].values():
        assert set(v["checks"])=={"a","y"}
        assert v["valid"]==v["conventional"]==all(x["ok"] for x in v["checks"].values())
        for cell in v["checks"].values():
            if c["pr"]==TOP:
                assert cell["ok"]==(cell["changed"]==0)
            else:
                assert cell["ok"]==(cell["fraction"] is not None and cell["fraction"]<=1)
        ok=ok and v["valid"]
    assert ok==check["valid"]
    return ok


def checked(folder,p,r,root=RESULTS):
    spec,sections=validate(root)
    v=data(folder/f"{p}-{r}.jsonl.gz")
    head,meta=v[:2]
    assert head["seed"]==seed(p,r) and head["kind"]=="env" and v[-1]["kind"]=="done"
    assert all(source(k,h) for k,h in head["digest"].items())
    assert meta["kind"]=="panel" and (meta["pr"],meta["run"],meta["smoke"])==(p,r,r==3)
    assert meta["builds"]==[t for t in read(root/"framework_builds.csv") if t["pr"]==str(p)]
    assert meta["controls"]==spec and meta["sections"]==sections
    assert all(s["other"]==0 for s in flatten_hw(v))
    assert v[-2]["kind"]=="complete"
    tests=order(p,r)
    assert len(tests)==v[-2]["count"]
    grouped=groupby(v[2:-2],key=lambda x:x["pos"])
    bad=[]
    for idx,(t,(i,series)) in enumerate(zip(tests,grouped,strict=True)):
        seq=list(series)
        assert i==idx and all((w["index"],w["pr"],w["run"])==(t["index"],p,r) for w in seq)
        c,first,setup,capture=seq[:4]
        assert c["kind"]=="case" and c["params"]==t and c["input_seed"]==data_seed(t,r) and c["shared"]
        assert len(c["signature"])==64
        if p==RMS:
            assert c["scale_alignment"]=={x:{"shift1":2,"shift4":8}.get(x,0) for x in ARMS[p]}
        else:
            assert not c["scale_alignment"]
        assert c["flags"]=={x:{"c1":1,"c2":2,"c5":5,"four":1,"split":2}.get(x,0) for x in ARMS[p]}
        assert setup["kind"]=="setup" and captured(t,setup["nodes"])==setup["paths"]
        assert first["stage"]=="direct" and capture["stage"]=="captured"
        checks=[x for x in seq if x["kind"]=="check"]
        state=[good(t,u) for u in checks]
        valid=all(state)
        end=seq[-1]
        assert end["kind"]=="finish" and end["valid"]==valid and end["elapsed"]>=setup["elapsed"]>0
        clocks=seq[4:-1:2]
        assert len(seq)==5+2*len(clocks)
        assert Counter(u["stage"] for u in checks)==Counter(["direct","captured"]+[u["phase"] for u in clocks])
        assert sorted(x["phase"] for x in clocks)==(sorted(PREP) if r!=3 and all(state[:2]) else [])
        for x in clocks:
            assert x["kind"]=="time" and (x["prep"],x["inner"])==(PREP[x["phase"]],1)
            assert set(x["samples"])=={"edit_"+a for a in ARMS[p]}
            assert len(x["order"])==31 and all(sorted(s)==sorted(x["samples"]) for s in x["order"])
            assert min(min(z) for z in x["samples"].values())>0 and all(len(z)==31 for z in x["samples"].values())
            assert x["wall_s"]>0
        if not valid:
            bad.append(t["index"])
        yield t,c,setup,valid,clocks
    assert bad==v[-2]["failures"]


def health(folder,p,r):
    return [t["index"] for t,_,_,valid,_ in checked(folder,p,r) if not valid]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    cli=ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--pr",type=int,nargs="+",choices=TARGETS,default=TARGETS)
    cli.add_argument("--run",type=int,nargs="+",choices=(0,1,2),default=(0,1,2))
    cli.add_argument("--out",type=Path,default=ROOT)
    cli.add_argument("--preflight",type=Path,default=DRY)
    a=cli.parse_args()
    assert a.out.resolve()!=a.preflight.resolve()
    verify()
    if not a.smoke:
        for p in TARGETS:
            assert not health(a.preflight,p,3)
    folder=a.preflight if a.smoke else a.out
    for r in (3,) if a.smoke else a.run:
        prs=list(a.pr)
        Random(1941221+r*7001).shuffle(prs)
        for p in prs:
            print("BEGIN",p,r,now(),flush=True)
            if not (folder/f"{p}-{r}.jsonl.gz").is_file():
                subprocess.run([sys.executable,"-u","-m","experiments.merge.unit_dispatch","--pr",str(p),
                                "--run",str(r%3),"--out",str(folder)]+(["--smoke"] if r==3 else []),check=True)
            failed=health(folder,p,r)
            print("END",p,r,now(),"invalid",failed,flush=True)
            if a.smoke:
                assert not failed


if __name__=="__main__":
    main()
