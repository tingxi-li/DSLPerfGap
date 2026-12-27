"""Run the exploratory reduction, NF4 and INT8 studies in three sequential passes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from .build import RESULTS
from .execute import complete

# The controller does not import torch or create a CUDA context.
JOBS = {
    "reductions": {
        "12858":["--pr","12858"],"12859":["--pr","12859"],
        "952":["--pr","952"],"tile":["--pr","952","--tile"]},
    "bnb_scope": {f"{pr}-{name}":["--pr",str(pr),"--model",name]
                  for pr,models in ((1746,("tiny","qwen")),(1949,("tiny","qwen","q3","smol17")))
                  for name in models},
    "split":{"grid":[]},
}


def main(args):
    selected = [(k,n) for k in args.study for n in JOBS[k] if not args.only or n in args.only]
    assert selected and (not args.only or set(args.only)=={n for _,n in selected})
    if args.smoke:
        assert args.out.resolve()!=RESULTS.resolve()
    failures = []
    for r in args.run:
        order=[x for x in selected if x[0]!="split"]
        random.Random(198630+r).shuffle(order)
        # Preserve the entire original shuffle. Add the separate intervention last.
        order.extend(x for x in selected if x[0]=="split")
        for k,n in order:
            f=args.out/k/f"{n}-{r}.jsonl.gz"
            cmd=[sys.executable,"-u","-m","experiments.merge."+k,*JOBS[k][n],
                 "--run",str(r),"--out",str(f.parent)]
            if args.smoke:
                cmd.append("--smoke")
            if args.show:
                print(*cmd)
                continue
            record=dict(study=k,name=n,run=r,smoke=args.smoke)
            try:
                if complete(f,args.smoke):
                    continue
                record["start"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
                print("BEGIN",record,flush=True)
                start=time.monotonic()
                status=subprocess.run(cmd).returncode
                record.update(exit=status,elapsed_s=round(time.monotonic()-start,3))
                if status or not complete(f,args.smoke):
                    raise RuntimeError(f"failed {f}")
            except Exception as e:
                failures.append((k,n,r,repr(e)))
                record.update(error=repr(e))
            args.out.mkdir(parents=True,exist_ok=True)
            with (args.out/"attempts.jsonl").open("a") as out:
                print(json.dumps(record),file=out)
            print("END",record,flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,nargs="+",choices=(0,1,2),default=[0,1,2])
    p.add_argument("--study",nargs="+",choices=list(JOBS),default=list(JOBS))
    p.add_argument("--only",nargs="+")
    p.add_argument("--out",type=Path,default=RESULTS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--show",action="store_true")
    main(p.parse_args())
