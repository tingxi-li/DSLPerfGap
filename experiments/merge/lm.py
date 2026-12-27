"""M. Same-stack forward replay of historical LMDeploy implementations."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .driver_graph import launches
from .lanes import Restore
from .lm_design import ARMS,BLOCKS,PHASES,SM,draw,seed,sequence,verify
from .lm_extract import load
from .lm_frame import OPS,SIDES,TIP
from .lm_inputs import TOL,Task

FILES=("lm.py","lm_design.py","lm_frame.py","lm_inputs.py","lm_extract.py","lm_grid.csv",
       "lm_frame.csv","lm_modules.csv","lm_pairs.csv","LMDEPLOY.md","LM_EXEC.md",
       "driver_graph.py","design.py","lanes.py","LM_STRIDE.md")


def capture(fn):
    graph=torch.cuda.CUDAGraph(keep_graph=True)
    graph.capture_begin()
    y=fn()
    graph.capture_end()
    graph.instantiate()
    def replay():
        graph.replay()
        return y
    return replay,launches(graph)


def test(run,q,r,ops,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    task=Task(q,r)
    prepared=sync_time()
    run.write("case",params=q,draw=draw(q,r),meta=task.meta,prepare=prepared-start)
    funcs={k:partial(task.call,ops["old" if k=="aa" else k]) for k in ARMS}
    def validate(calls,stage):
        stats={}
        for arm in run.order(ARMS):
            task.reset()
            stats[arm]=task.compare(calls[arm]())
        intact=task.intact()
        ok=intact and all(z["valid"] for z in stats.values())
        run.write("check",stage=stage,results=stats,intact=intact,valid=ok)
        return ok
    def warm(calls):
        for _ in range(3):
            for h in run.order(ARMS):
                task.reset()
                calls[h]()
        sync_time()
    ok=validate(funcs,"initial")
    built=sync_time()
    if ok:
        warm(funcs)
        graphs,nodes={},{}
        for k in run.order(ARMS):
            task.reset()
            graphs[k],nodes[k]=capture(funcs[k])
        modes=run.order(PHASES)
        run.write("setup",nodes=nodes,modes=modes,allocated=torch.cuda.memory_allocated())
        ok=validate(graphs,"capture")
        for phase in modes:
            if not ok:
                break
            methods=graphs if phase=="graph" else funcs
            if not smoke:
                warm(methods)
                buffer=run.scratch
                run.scratch=Restore(buffer,task.reset)
                try:
                    run.bench(methods,phase,blocks=BLOCKS,warm=0,prep="evict",restore=True)
                finally:
                    run.scratch=buffer
            ok=validate(methods,phase)
    run.write("finish",valid=ok,elapsed=sync_time()-start,first=built-prepared,hw=telemetry())
    return ok


@torch.no_grad()
def main(args):
    p,r=args.pr,args.run
    verify()
    ledger={}
    ops={}
    for side in SIDES:
        ledger[side],_,ops[side]=load(p,side)
    with session(args.out/f"{p}-{r}.jsonl.gz",seed(p,r),[HERE/f for f in FILES]) as run:
        cases=sequence(p,r)
        device=torch.cuda.get_device_properties(0)
        assert device.multi_processor_count==SM
        run.write("configuration",pr=p,run=r,smoke=args.smoke,tip=TIP,builds=ledger,tol=TOL,
                  sm=device.multi_processor_count,arch=[device.major,device.minor])
        failed=[]
        for pos,q in enumerate(cases):
            run.tags=dict(pr=p,run=r,position=pos,index=q["index"])
            print("Start",p,r,pos,q["index"],q["stage"],flush=True)
            if not test(run,q,r,ops,args.smoke):
                print("Outside tolerance",p,q["index"],flush=True)
                failed.append(q["index"])
        run.tags={}
        run.write("complete",n=len(cases),failures=failed)
        print("Complete",p,r,len(cases),failed)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,required=True,choices=OPS)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--out",type=Path,default=RESULTS/"lm")
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args())
