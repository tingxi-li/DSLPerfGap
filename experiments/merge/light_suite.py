"""Require a complete untimed preflight before timed LightLLM passes."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import subprocess
import sys

from .build import RESULTS
from .light_frame import FRAME,HERE,MANIFEST,read
from .light_design import schedule,input_seed,launch_seed
from .stats import data,flatten_hw

ROOT=RESULTS/"light"
SMOKE=HERE/"attempts/light_preflight"


def check(folder,p,r):
    rec=data(folder/f"{p}-{r}.jsonl.gz")
    cfg=rec[1]
    assert rec[0]["seed"]==launch_seed(p,r) and cfg["input_seed"]==input_seed(p,r)
    assert (cfg["pr"],cfg["run"],cfg["smoke"])==(p,r,r==3)
    assert cfg["sources"]==[q for q in read(MANIFEST) if int(q["pr"])==p]
    todo=schedule(p,r)
    assert cfg["indices"]==[t["index"] for t in todo]
    open_=[a for a in rec if a["kind"]=="open_input"]
    close=[a for a in rec if a["kind"]=="close_input"]
    assert cfg["n"]==len(todo)==len(open_)==len(close)==rec[-2]["count"]
    assert all(x["other"]==0 for x in flatten_hw(rec))
    for j,(t,a,b) in enumerate(zip(todo,open_,close,strict=True)):
        assert a["q"]==t and t["index"]==a["index"]==b["index"]
        assert j==a["pos"]==b["pos"] and b["cost"]>0
    failures=[x["index"] for x in close if not x["ok"]]
    assert failures==rec[-2]["failures"]
    tests=[x for x in rec if x["kind"]=="check"]
    if not failures:
        assert len(tests)==6*len(todo) and all(x["valid"] and x["intact"] for x in tests)
    if r==3:
        assert not any(x["kind"] in ("time","published") for x in rec)
    return failures


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--pr",type=int,choices=FRAME,nargs="+",default=FRAME)
    cli.add_argument("--run",type=int,choices=range(3),nargs="+",default=(0,1,2))
    cli.add_argument("--preflight",type=Path,default=SMOKE)
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    assert a.out.resolve()!=a.preflight.resolve()
    folder=a.preflight if a.smoke else a.out
    if not a.smoke:
        for p in FRAME:
            assert not check(a.preflight,p,3)
    errors=[]
    for r in (3,) if a.smoke else a.run:
        prs=list(a.pr)
        Random(1721911+2839*r).shuffle(prs)
        for p in prs:
            path=folder/f"{p}-{r}.jsonl.gz"
            print("BEGIN",p,r,now(),flush=True)
            try:
                if not path.exists():
                    cmd=[sys.executable,"-u","-m","experiments.merge.light",
                         "--pr",str(p),"--run",str(r),"--out",str(folder)]
                    subprocess.run(cmd,check=True)
                failures=check(folder,p,r)
                if r==3 and failures:
                    errors.append((p,r,failures))
                print("END",p,r,now(),"invalid",failures,flush=True)
            except Exception as exc:
                print("ERROR",p,r,repr(exc),flush=True)
                errors.append((p,r,repr(exc)))
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    main()
