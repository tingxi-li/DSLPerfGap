"""Run the frozen author-neighbor grid through the original five forward harnesses."""
from argparse import ArgumentParser
from contextlib import ExitStack,nullcontext
from functools import partial
import importlib
from pathlib import Path

import torch
from experiments.pilot.common import session, sync_time, telemetry
from .build import HERE, RESULTS
from .neighbors_design import (FRAME, GRID, ORIGINS, EDITS, read, encode,
                                construct, schedule, launch_seed, input_seed)

ROOT=RESULTS/"neighbors"
MODULES={"I":"ggml","J":"ort","K":"aten","L":"lanes","FW":"framework"}
FILES=("NEIGHBORS.md","NEIGHBORS_BUDGET.md","neighbors.py","neighbors_design.py",
       "neighbors_budget_design.py","neighbors_grid.csv","neighbors_origins.csv",
       "neighbors_edits.csv","neighbors_order.csv","locked.sh")


def load(module,stack,p):
    f=FRAME[p]
    if f=="I":
        builds={s:module.library(p,s)[1] for s in ("old","new")}
        assert all(builds["old"][k]==builds["new"][k] for k in ("commands","cccl","arch"))
        return dict(builds=builds),{}
    if f in ("K","L"):
        builds,ops=module.load(p)
        return dict(builds=builds),dict(ops=ops)
    builds=[t for t in module.manifest() if int(t["pr"])==p]
    assert sorted(t["side"] for t in builds)==["new","old"]
    if f=="FW":
        stream=torch.cuda.current_stream().cuda_stream
        handle,version=stack.enter_context(module.dnn(stream))
        return dict(builds=builds,cudnn=version),dict(stream=stream,handle=handle)
    return dict(builds=builds),{}


def check_only(run,funcs,phase,**kwargs):
    """The ggml runner has no built-in mode for checking without timing."""
    del kwargs
    for a in run.order(funcs):
        funcs[a]()
    run.write("dry_call",phase=phase)


def evaluate(run,mod,q,r,env,smoke):
    p=q["pr"]
    f=FRAME[p]
    if f=="I":
        return mod.benchmark(run,p,q)
    if f=="J":
        with ExitStack() as stack:
            return mod.measure(run,q,stack,smoke)
    if f=="FW":
        return mod.evaluate(run,q,**env,smoke=smoke)
    return mod.case(run,q,r,**env,smoke=smoke)


def files(module):
    return [str(HERE/n) for n in dict.fromkeys((*FILES,*module.FILES))]


def validate_inputs(p):
    _,edges,cases=construct(p)
    for path,expected in ((GRID,cases),(EDITS,edges)):
        recorded=[x for x in read(path) if int(x["pr"])==p]
        assert recorded==[{k:str(v) for k,v in x.items()} for x in expected]
    origins=[t for t in read(ORIGINS) if int(t["pr"])==p]
    assert len(origins)==sum(r["overlap"]=="public" for r in cases)
    return origins[0]["phase"]


def main(a):
    p=a.pr
    f=FRAME[p]
    if a.smoke:
        assert a.out.resolve()!=ROOT.resolve()
    elif a.only or a.skip:
        raise ValueError("Use the full schedule for timing")
    r=3 if a.smoke else a.run
    assert r in (0,1,2,3)
    phase=validate_inputs(p)
    mod=importlib.import_module("."+MODULES[f],package=__package__)
    tasks=schedule(p,r)
    if a.only or a.skip:
        tasks=[q for q in tasks if (a.only is None or q["index"] in a.only) and q["index"] not in a.skip]
    assert tasks
    path=a.out/f"{p}-{r}.jsonl.gz"
    context=torch.inference_mode if f in ("FW","J") else torch.no_grad if f=="L" else nullcontext
    with context(), session(path,launch_seed(p,r),files(mod)) as run, ExitStack() as stack:
        builds,env=load(mod,stack,p)
        if f=="I" and a.smoke:
            run.bench=partial(check_only,run)
        seed=input_seed(p,r)
        run.write("configuration",pr=p,frame=f,run=r,smoke=a.smoke,n=len(tasks),phase=phase,
                  input_seed=seed,indices=[q["index"] for q in tasks],**builds)
        failed=[]
        for pos,q in enumerate(tasks):
            torch.cuda.empty_cache()
            idx=q["index"]
            run.tags=dict(pr=p,run=r,index=idx,pos=pos)
            print("start",p,r,pos+1,len(tasks),idx,flush=True)
            start=sync_time()
            torch.manual_seed(seed)
            if f in ("K","L"):
                assert mod.draw(q,r)==seed
            run.write("open_input",q=encode(q))
            ok=evaluate(run,mod,q,r,env,a.smoke)
            elapsed=sync_time()-start
            run.write("close_input",ok=bool(ok),cost=elapsed,hw=telemetry())
            if not ok:
                failed.append(idx)
                print("invalid",p,r,idx,flush=True)
        run.tags={}
        run.write("complete",count=len(tasks),failures=failed,hw=telemetry())
        print("complete",p,r,len(tasks),failed,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",required=True,type=int,choices=FRAME)
    parser.add_argument("--run",type=int,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--only",nargs="+",type=int)
    parser.add_argument("--skip",nargs="*",type=int,default=[])
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    if not args.smoke and args.run is None:
        parser.error("Specify a run for timing")
    main(args)
