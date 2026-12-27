"""Run the six separate NF4 integrations in one fixed, serial schedule."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
from random import Random
import subprocess
import sys

from .clock_checks import read,health
from .clock_design import ROUNDS,SETTINGS,FOLDER,PRE,path


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def many(args):
    dest=args.preflight if args.smoke else args.out
    assert args.preflight.resolve()!=args.out.resolve()
    if not args.smoke:
        for p,m in SETTINGS:
            assert health(p,read(args.preflight,p,m,3))[:2]==(0,0)
    bad=[]
    for r in ((3,) if args.smoke else args.run):
        chosen=list(SETTINGS)
        Random(814293092+r).shuffle(chosen)
        for p,m in chosen:
            print("BEGIN",p,m,r,now(),flush=True)
            if not path(dest,p,m,r).exists():
                cmd=[sys.executable,"-u","-m","experiments.merge.forward_clock","--model",m,
                     "--pr",str(p),"--run",str(r),"--out",str(dest)]
                subprocess.run(cmd,check=True)
            a,b,c,d=health(p,read(dest,p,m,r))
            print("END",p,m,r,now(),"invalid",a,"mismatch",b,"pending",c,d,flush=True)
            if a or b:
                bad.append((p,m,r,a,b))
    if args.smoke and bad:
        raise ValueError(bad)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--preflight",type=Path,default=PRE)
    cli.add_argument("--out",type=Path,default=FOLDER)
    cli.add_argument("--run",nargs="+",type=int,choices=ROUNDS,default=ROUNDS)
    cli.add_argument("--smoke",action="store_true")
    many(cli.parse_args())
