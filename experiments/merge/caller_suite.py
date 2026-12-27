"""Serial driver and offline protocol checks for the model call tests."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from .build import RESULTS,HERE
from .caller_menu import OFFSET,PRS,encode
from .caller_order import FRAME,ROUNDS,SWEEP,task,slot,arm_seed,jobs,verify,input_seed,launch_seed
from .neighbors_suite import now
from .stats import data

ROOT=RESULTS/"caller"
SMOKE=HERE/"attempts/caller_preflight"


def location(dest,p,r,rule):
    return dest/f"{p}-{r}-{rule}.jsonl.gz"


def validate(path,p,r,rule):
    records=data(path)
    first=records[1]
    t=slot(r,rule)
    assert records[0]["seed"]==launch_seed(p,t) and first["kind"]=="configuration"
    assert first["pr"]==p and first["run"]==r and first["slot"]==t
    assert first["rule"]==rule and first["frame"]==FRAME[p] and first["smoke"]==(r==3)
    assert first["input_seed"]==input_seed(p,t)
    assert first["phase"]==("direct" if FRAME[p]=="I" else "graph")
    assert len(first["variants"])==2*int(p in (11053,72225))
    plan=task(p,r,rule)
    assert first["indices"]==[q["index"] for q in plan]
    assert first["n"]==len(plan)==records[-2]["count"] and records[-2]["kind"]=="complete"
    assert all(not x["hw"]["other"] for x in records if "hw" in x)
    starts=[x for x in records if x["kind"]=="open_input"]
    stops=[x for x in records if x["kind"]=="close_input"]
    fail=[]
    for j,(q,a,b) in enumerate(zip(plan,starts,stops,strict=True)):
        assert a["pos"]==b["pos"]==j and a["index"]==b["index"]==q["index"]
        assert a["extra"]==b["extra"]==(q["index"]>=OFFSET)
        assert encode(a["q"])==encode(q) and b["cost"]>0
        assert a["arm_seed"]==arm_seed(p,r,rule,q["index"])
        if not b["ok"]:
            fail.append(q["index"])
    assert records[-2]["failures"]==fail
    if r==3:
        assert all(x["kind"]!="time" for x in records)
    return records


def main(args):
    verify()
    smoke=args.smoke
    if not smoke:
        for p in args.pr:
            validate(location(args.preflight,p,3,SWEEP),p,3,SWEEP)
    errors=[]
    for sweep in ([True] if smoke or args.sweep else [False] if args.orders else [True,False]):
        for r in ((3,) if smoke else ROUNDS):
            for j,(p,rule) in enumerate(jobs(r,sweep)):
                if p not in args.pr:
                    continue
                print("BEGIN",r,j,p,rule,now(),flush=True)
                target=location(args.preflight if smoke else args.out,p,r,rule)
                if not target.exists():
                    cmd=[sys.executable,"-u","-m","experiments.merge.caller_trial",
                         "--pr",str(p),"--run",str(r),"--rule",rule,"--path",str(target)]
                    result=subprocess.run(cmd)
                    if result.returncode:
                        print("ERROR",r,j,p,rule,result.returncode,flush=True)
                        errors.append((r,j,p,rule,result.returncode))
                        continue
                try:
                    rows=validate(target,p,r,rule)
                    print("END",r,j,p,rule,now(),rows[-1]["s"],rows[-2]["failures"],flush=True)
                except Exception as ex:
                    print("ERROR",r,j,p,rule,repr(ex),flush=True)
                    errors.append((r,j,p,rule,repr(ex)))
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    g=c.add_mutually_exclusive_group()
    g.add_argument("--smoke",action="store_true")
    g.add_argument("--orders",action="store_true")
    g.add_argument("--sweep",action="store_true")
    c.add_argument("--pr",type=int,nargs="+",choices=PRS,default=PRS)
    c.add_argument("--out",type=Path,default=ROOT)
    c.add_argument("--preflight",type=Path,default=SMOKE)
    main(c.parse_args())
