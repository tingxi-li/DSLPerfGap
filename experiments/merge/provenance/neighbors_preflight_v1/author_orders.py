"""Serial queue for the public-first replication, with one log per policy and PR in each round."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from .build import RESULTS
from .author_order_design import (FRAME, RULES, ROUNDS, task, slot, arms, jobs, verify, input_seed, launch_seed)
from .neighbors_design import encode
from .neighbors_suite import SMOKE, check, now
from .stats import data

ROOT=RESULTS/"author_orders"


def location(dest,p,r,rule):
    return dest/f"{p}-{r}-{rule}.jsonl.gz"


def validate(path,p,r,rule):
    records=data(path)
    first=records[1]
    assert records[0]["seed"]==launch_seed(p,slot(r))
    assert first["pr"]==p and first["run"]==r and first["slot"]==slot(r)
    assert first["rule"]==rule and first["frame"]==FRAME[p] and not first["smoke"]
    assert first["input_seed"]==input_seed(p,slot(r))
    assert first["phase"]==("direct" if FRAME[p]=="I" else "graph")
    plan=task(p,r,rule)
    assert first["indices"]==[q["index"] for q in plan]
    assert first["n"]==len(plan)==records[-2]["count"] and records[-2]["kind"]=="complete"
    assert all(not t["hw"]["other"] for t in records if "hw" in t)
    starts=[t for t in records if t["kind"]=="open_input"]
    stops=[t for t in records if t["kind"]=="close_input"]
    fail=[]
    for j,(q,a,b) in enumerate(zip(plan,starts,stops,strict=True)):
        assert a["pos"]==b["pos"]==j
        assert encode(a["q"])==encode(q) and b["cost"]>0
        assert a["arm_seed"]==arms(p,r,q["index"])
        if not b["ok"]:
            fail.append(q["index"])
    assert records[-2]["failures"]==fail
    return records


def main(args):
    verify()
    for p in args.pr:
        assert not check(args.preflight,p,3)
    errors=[]
    for r in args.run:
        for j,(p,rule) in enumerate(jobs(r)):
            if p not in args.pr or rule not in args.rule:
                continue
            target=location(args.out,p,r,rule)
            print("BEGIN",r,j,p,rule,now(),flush=True)
            if not target.exists():
                cmd=[sys.executable,"-u","-m","experiments.merge.author_trial",
                     "--pr",str(p),"--run",str(r),"--rule",rule,"--path",str(target)]
                result=subprocess.run(cmd)
                if result.returncode:
                    print("ERROR",r,j,p,rule,result.returncode,flush=True)
                    errors.append((r,j,p,rule,result.returncode))
                    continue
            try:
                records=validate(target,p,r,rule)
                print("END",r,j,p,rule,now(),records[-1]["s"],records[-2]["failures"],flush=True)
            except Exception as ex:
                print("ERROR",r,j,p,rule,repr(ex),flush=True)
                errors.append((r,j,p,rule,repr(ex)))
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    c.add_argument("--pr",type=int,nargs="+",choices=FRAME,default=tuple(FRAME))
    c.add_argument("--run",type=int,nargs="+",choices=ROUNDS,default=ROUNDS)
    c.add_argument("--rule",nargs="+",choices=RULES,default=RULES)
    c.add_argument("--out",type=Path,default=ROOT)
    c.add_argument("--preflight",type=Path,default=SMOKE)
    main(c.parse_args())
