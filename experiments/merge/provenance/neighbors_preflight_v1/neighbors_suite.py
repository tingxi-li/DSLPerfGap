"""One preflight or three sequential passes. Each PR has an isolated process."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import subprocess
import sys

from .build import HERE, RESULTS
from .neighbors_design import FRAME, launch_seed, schedule, input_seed, encode
from .stats import data

SMOKE=HERE/"attempts/neighbors_preflight"
ROOT=RESULTS/"neighbors"


def check(directory,p,r):
    path=directory/f"{p}-{r}.jsonl.gz"
    rec=data(path)
    first=rec[1]
    assert rec[0]["seed"]==launch_seed(p,r)
    assert (first["pr"],first["run"],first["frame"],first["smoke"])==(p,r,FRAME[p],r==3)
    assert first["input_seed"]==input_seed(p,r)
    expected=schedule(p,r)
    starts=[t for t in rec if t["kind"]=="open_input"]
    ends=[t for t in rec if t["kind"]=="close_input"]
    last=rec[-2]
    assert last["kind"]=="complete" and last["count"]==len(expected)==len(starts)==len(ends)==first["n"]
    assert [q["index"] for q in expected]==first["indices"]
    for i,(q,t,u) in enumerate(zip(expected,starts,ends,strict=True)):
        assert t["q"]==encode(q) and t["pos"]==u["pos"]==i
        assert q["index"]==t["index"]==u["index"]
        assert u["cost"]>0 and u["hw"]["other"]==0
    if r==3:
        assert not any(x["kind"]=="time" for x in rec)
    fail=[t["index"] for t in ends if not t["ok"]]
    assert fail==last["failures"]
    return fail


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def many(prs,passes,dest):
    errors=[]
    for r in passes:
        todo=list(prs)
        Random(501185+r*1102).shuffle(todo)
        for p in todo:
            path=dest/f"{p}-{r}.jsonl.gz"
            print("BEGIN",p,r,now(),flush=True)
            if not path.exists():
                command=[sys.executable,"-u","-m","experiments.merge.neighbors",
                         "--out",str(dest),"--pr",str(p)]
                command+=(["--smoke"] if r==3 else ["--run",str(r)])
                code=subprocess.run(command).returncode
                if code:
                    print("ERROR",p,r,"process exit",code,flush=True)
                    errors.append((p,r,code))
                    continue
            try:
                failures=check(dest,p,r)
                if r==3 and failures:
                    errors.append((p,r,failures))
                print("END",p,r,now(),"invalid",failures,flush=True)
            except Exception as exc:
                print("ERROR",p,r,repr(exc),flush=True)
                errors.append((p,r,repr(exc)))
    if errors:
        raise RuntimeError(errors)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--pr",nargs="+",type=int,choices=FRAME,default=tuple(FRAME))
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--run",nargs="+",choices=range(3),type=int,default=(0,1,2))
    cli.add_argument("--preflight",type=Path,default=SMOKE)
    cli.add_argument("--out",type=Path,default=ROOT)
    args=cli.parse_args()
    assert args.preflight.resolve()!=args.out.resolve()
    if args.smoke:
        many(args.pr,(3,),args.preflight)
    else:
        for p in args.pr:
            assert not check(args.preflight,p,3)
        many(args.pr,args.run,args.out)


if __name__=="__main__":
    main()
