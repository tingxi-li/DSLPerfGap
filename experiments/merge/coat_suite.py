"""Single-device CoaT scheduler. Verify a complete untimed preflight before measurement."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
from random import Random
import subprocess
import sys

from .build import HERE,RESULTS
from .coat_design import MODELS,ROUNDS,check
from .coat_checks import load

PRE=HERE/"attempts/coat_preflight"
ROOT=RESULTS/"coat"


def many(args):
    check()
    dest=args.preflight if args.smoke else args.out
    assert args.out.resolve()!=args.preflight.resolve()
    if not args.smoke:
        for model in args.models:
            load(args.preflight,model,3)
    for r in ((3,) if args.smoke else args.run):
        todo=list(args.models)
        if r!=3:
            Random(3908261+r).shuffle(todo)
        for model in todo:
            print("BEGIN",model,r,datetime.now(timezone.utc).isoformat(timespec="seconds"),flush=True)
            path=dest/f"{model}-{r}.jsonl.gz"
            if not path.exists():
                cmd=[sys.executable,"-u","-m","experiments.merge.coat","--model",model,"--out",str(dest)]
                cmd+=["--smoke"] if args.smoke else ["--run",str(r)]
                subprocess.run(cmd,check=True)
            parts=load(dest,model,r)
            invalid=sum(not q["valid"] for part in parts.values() for t in part if t["kind"] in ("check","logits")
                        for q in t["quality"].values())
            print("END",model,r,datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "invalid",invalid,flush=True)
            if args.smoke and invalid:
                raise ValueError("Check numerical results before timing")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--run",nargs="+",choices=ROUNDS,type=int,default=ROUNDS)
    p.add_argument("--preflight",type=Path,default=PRE)
    p.add_argument("--out",type=Path,default=ROOT)
    many(p.parse_args())
