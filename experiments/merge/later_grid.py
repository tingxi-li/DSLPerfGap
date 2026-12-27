"""Remeasure held reversals and missing combinations in the original I–M bindings."""
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
from importlib import import_module
from pathlib import Path

import torch

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .later_grid_plan import FRAME, MODULE, draw_id, schedule, seed, spec

FILES=("LATER_GRID.md","later_grid.py","later_grid_plan.py","later_grid_inputs.csv","match.py","stats.py",
       "review_coordinates.py","locked.sh")


def context(f):
    if f=="J":
        return torch.inference_mode()
    if f in "LM":
        return torch.no_grad()
    return nullcontext()


def load(mod,frame,p):
    if frame=="I":
        meta={s:mod.library(p,s)[1] for s in ("old","new")}
        assert all(meta["old"][k]==meta["new"][k] for k in ("commands","arch","cccl"))
        return meta,None
    mod.verify()
    if frame=="J":
        return [z for z in mod.manifest() if int(z["pr"])==p],None
    if frame=="M":
        ledger,ops={},{}
        for side in mod.SIDES:
            ledger[side],_,ops[side]=mod.load(p,side)
        return ledger,ops
    return mod.load(p)


def launch(mod,frame,ops,run,t,r,smoke):
    q=spec(t)
    p=t["pr"]
    trial=draw_id(r,smoke)
    if frame in "IJ":
        draw=seed(p,r,smoke)+500_000_000
        torch.manual_seed(draw)
    else:
        draw=mod.draw(q,trial)
    run.write("settings",record=t,settings=q,data_seed=draw)
    if frame=="I":
        return mod.benchmark(run,p,q)
    if frame=="J":
        with ExitStack() as cleanup:
            return mod.measure(run,q,cleanup,smoke)
    if frame=="M":
        return mod.test(run,q,trial,ops,smoke)
    return mod.case(run,q,trial,ops,smoke)


def main(args):
    p,r,smoke=args.pr,args.run,args.smoke
    dest=args.out/f"{p}-{r}.jsonl.gz"
    if smoke:
        assert r==0 and not dest.resolve().is_relative_to(RESULTS.resolve())
    frame=FRAME[p]
    mod=import_module("."+MODULE[frame],package=__package__)
    files=[HERE/k for k in dict.fromkeys((*FILES,*mod.FILES))]
    assert all(path.is_file() for path in files)
    with context(frame), session(dest,seed(p,r,smoke),files) as run:
        meta,ops=load(mod,frame,p)
        work=schedule(p,r,smoke)
        run.tags=dict(pr=p,run=r,frame=frame)
        run.write("configuration",builds=meta,smoke=smoke,n=len(work))
        failures=[]
        for pos,t in enumerate(work):
            run.tags.update(index=t["index"],position=pos)
            print("Test",p,r,pos+1,len(work),t["index"],flush=True)
            if not launch(mod,frame,ops,run,t,r,smoke):
                failures.append(t["index"])
        run.tags={}
        run.write("complete",n=len(work),failures=failures,hw=telemetry())
        print("Complete",p,r,len(work),failures,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--pr",required=True,choices=sorted(FRAME),type=int)
    cli.add_argument("--run",choices=range(3),required=True,type=int)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",default=RESULTS/"later_grid",type=Path)
    main(cli.parse_args())
