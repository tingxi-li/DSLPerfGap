"""Time repeated submissions inside test-backend-ops, keeping the original graph."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from time import perf_counter

from experiments.pilot.common import session,telemetry
from .build import HERE,RESULTS
from .design import read
from .submit_build import MANIFEST,binary,digest
from .submit_design import cases,command,seed
from .submit_report import parse

FILES=("SUBMIT.md","submit_build.py","ggml_events.cpp","submit_design.py","submit.py","topk_build.py","locked.sh")


def main(args):
    compiled={x["side"]:x for x in read(RESULTS/MANIFEST)}
    for side,item in compiled.items():
        assert digest(binary(side).read_bytes())==item["executable"]
    path=args.out/f"sub-{args.run}.jsonl.gz"
    with session(path,seed(args.run),[str(HERE/f) for f in FILES]) as log:
        log.write("monitor",run=args.run,smoke=args.smoke,compiled=compiled)
        for i,spec in enumerate(cases(args.run,args.smoke)):
            a=spec["side"]
            cmd=command(spec)
            env=dict(os.environ,MERGE_NODES=str(spec["cap"]),MERGE_SEED=str(spec["seed"]))
            env.pop("GGML_CUDA_DISABLE_GRAPHS",None)
            print("starting",i,spec,flush=True)
            start=perf_counter()
            call=subprocess.run([binary(a),*cmd],text=True,capture_output=True,env=env)
            item=dict(**spec,cmd=cmd,stdout=call.stdout,stderr=call.stderr,returncode=call.returncode,
                      wall=perf_counter()-start,hw=telemetry())
            log.write("measurement",**item)
            record,phases,rows=parse(item)
            print("finished",i,record["timed"],record["extra"],record["reused"],flush=True)
        log.write("complete",run=args.run,hw=telemetry())


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--run",type=int,required=True,choices=range(3))
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--out",type=Path,default=RESULTS/"submit")
    args=ap.parse_args()
    if args.smoke:
        assert args.out.resolve()!=(RESULTS/"submit").resolve()
    main(args)
