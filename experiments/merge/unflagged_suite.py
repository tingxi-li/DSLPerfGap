"""Block timing until every unflagged integration has passed structural checks."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from itertools import groupby
from pathlib import Path
from random import Random
import subprocess
import sys

from .audit import source
from .build import HERE,RESULTS
from .design import read
from .light_decisions import enough
from .stats import data,flatten_hw
from .unflagged_check import accepts,coherent
from .unflagged_plan import (ARG,FOUR,THREE,DW,MASK,SCAN,TEXT,ROOT,DRY,ALL,ARMS,BLOCKS,
                             plan,seed,inputs,sites,scopes,WEIGHTS,SOURCES)
from .warper_design import verify


def library(p,root):
    table,rev,key=("framework_builds","revision","library")
    if p==ARG:
        table,rev="ggml_build","sha"
    elif p in (FOUR,THREE):
        table,key="ort_builds","compiled"
    elif p in (MASK,SCAN,DW):
        table,key="lanes_builds","compiled"
    result=[[v[rev],v[key]] for v in read(root/(table+".csv")) if int(v["pr"])==p]
    assert len(result)==2 and len(set(x[0] for x in result))==2
    return result


def validate(t,c):
    model=t["phase"] in ("full","first")
    tests=t["checks"]
    assert set(tests)==set(ARMS)
    valid=tests["old"]["digest"]==tests["aa"]["digest"]
    for a,v in tests.items():
        assert len(v["digest"])==64
        count=(2 if c["pr"] in (THREE,FOUR) else 1) if model else (1 if t["phase"]=="site" else c["sites"])
        assert len(v["quality"])==count
        assert all(q["ok"]==accepts(c["pr"],q,model) for q in v["quality"])
        valid=valid and v["guards"] and v["written"] and all(q["ok"] for q in v["quality"])
    assert t["valid"]==(valid and t["inputs"])
    return t["valid"]


def checked(path,p,key,r,root=RESULTS):
    raw=data(path/f"{p}-{key}-{r}.jsonl.gz")
    env,h=raw[:2]
    assert env["seed"]==seed(p,key,r) and all(source(n,v) for n,v in env["digest"].items())
    assert all(x["other"]==0 for x in flatten_hw(raw))
    assert h["kind"]=="model" and (h["pr"],h["model"],h["run"],h["smoke"])==(p,key,r,r==3)
    assert sorted(h["upstream"])==sorted(library(p,root)) and h["cudnn"]>0
    vision=read(SOURCES)
    assert h["torchvision"]==vision[0]["version"]
    if p in TEXT:
        assets,src=verify()
        weights=[x for x in assets if x["model"]==key]
    else:
        src=vision
        weights=[x for x in read(WEIGHTS) if x["model"]==key]
        if not weights:
            weights=[x for x in read(HERE/"nms_assets.csv") if x["source"]==key]
    assert weights==[{k:str(v) for k,v in rec.items()} for rec in h["weights"]]
    assert src==h["sources"] and weights
    cases=plan(p,key,r)
    assert h["cases"]==cases and raw[-2]["kind"]=="complete"
    failed=[]
    result=[]
    for pos,(c,(j,entries)) in enumerate(zip(cases,groupby(raw[2:-2],key=lambda t:t["pos"]),strict=True)):
        rows=list(entries)
        assert j==pos and all((z["pr"],z["model"],z["index"],z["run"])==(p,key,c["index"],r) for z in rows)
        case,last=rows[0],rows[-1]
        assert last["kind"]=="finish" and last["seconds"]>0 and case["kind"]=="case" and case["c"]==c
        assert case["ids"]==inputs(key,r,c["batch"],c["context"])
        assert case["baseline"]==case["instrumented"] and len(case["baseline"])==len(case["reference"])==64
        assert case["input"] and all(len(v)==64 for v in case["input"].values())
        for i,(shape,desc) in enumerate(zip(sites(c),case["sites"],strict=True)):
            assert desc["index"]==i and desc["shape"]==shape["shape"]
            assert len(desc["input"])==len(desc["output"])==64
        seq=case["sequence"]
        assert sorted(seq)==sorted(scopes(key))
        assert not case["tied"] or (p==ARG and 0<case["tied"]<=c["batch"])
        setup=rows[1]
        assert setup["kind"]=="setup" and setup["composition"]==coherent(setup["traces"],key)
        n=len(seq)
        timed=len(rows)>3+n
        assert len(rows)==3+n+2*n*int(timed)
        assert [v["kind"] for v in rows[2:2+n]]==["check"]*n
        seen=[]
        for a,stage in enumerate(("before","after") if timed else ("before",)):
            block=rows[2+2*a*n:2+(2*a+1)*n]
            assert [(x["stage"],x["phase"]) for x in block]==[(stage,s) for s in seq]
            for t in block:
                seen.append(validate(t,c))
            if a==0:
                assert timed==(r!=3 and all(seen))
        assert last["valid"]==all(seen)
        if timed:
            times=rows[2+n:2+n*2]
            assert [v["phase"] for v in times]==seq
            for v in times:
                assert v["kind"]=="time" and v["wall_s"]>0 and v["inner"]==1
                assert v["prep"]==("evict" if v["phase"] in ("local","site") else None)
                assert len(v["order"])==BLOCKS and all(sorted(z)==sorted(ARMS) for z in v["order"])
                assert set(v["samples"])==set(ARMS)
                for z in v["samples"].values():
                    enough(z)
        if not last["valid"]:
            failed.append(pos)
        result.append(rows)
    assert failed==raw[-2]["failures"]
    return result,failed


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    options=ArgumentParser(description=__doc__)
    options.add_argument("--smoke",action="store_true")
    options.add_argument("--pr",nargs="+",type=int)
    options.add_argument("--run",nargs="+",choices=range(3),type=int,default=(0,1,2))
    options.add_argument("--out",type=Path,default=ROOT)
    options.add_argument("--preflight",type=Path,default=DRY)
    args=options.parse_args()
    assert args.out.resolve()!=args.preflight.resolve()
    path=args.preflight if args.smoke else args.out
    failures=[]
    for r in ((3,) if args.smoke else args.run):
        tasks=[(p,m) for p,m in ALL if not args.pr or p in args.pr]
        assert tasks
        Random(7785103+1009*r).shuffle(tasks)
        for p,key in tasks:
            print("BEGIN",p,key,r,now(),flush=True)
            try:
                if not args.smoke:
                    # Never time a combination that failed its end-to-end dry run.
                    _,bad=checked(args.preflight,p,key,3)
                    assert not bad,(p,key,bad)
                if not (path/f"{p}-{key}-{r}.jsonl.gz").exists():
                    subprocess.run([sys.executable,"-u","-m","experiments.merge.unflagged","--pr",str(p),
                                    "--model",key,"--out",str(path),"--run",str(r)],check=True)
                _,invalid=checked(path,p,key,r)
                if args.smoke and invalid:
                    failures.append((p,key,r))
                print("END",p,key,r,now(),"invalid",invalid,flush=True)
            except Exception as exc:
                failures.append((p,key,r))
                print("ERROR",p,key,r,repr(exc),flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=="__main__":
    main()
