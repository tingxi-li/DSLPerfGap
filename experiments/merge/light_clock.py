"""Cross timer and preceding work with launch preparation on fixed GPU calls."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE
from .light import capture
from .light_cases import make,bind,exact,reference,check
from .light_clock_call import bind as prepare,poison
from .light_clock_design import (ARMS,BLOCKS,CYCLES,DIRECT,GRAPH,PRS,READOUTS,ROOT,inputs,order,plan,seed)
from .light_design import check as verify
from .light_frame import bindings

FILES=("LIGHT_CLOCKS.md","light_clock.py","light_clock_call.py","light_clock_design.py",
       "light_clock_suite.py","light.py","light_cases.py","light_design.py","light_grid.csv",
       "light_frame.py","light_sources.csv","driver_graph.py","locked.sh")


def measure(run,calls,p,r,i):
    times={k:{a:[] for a in ARMS} for k in READOUTS}
    pending={a:[] for a in ARMS}
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    schedule=order(p,r,i)
    for _ in range(4):
        for key in run.order(calls):
            calls[key]()
    run.scratch.fill_(1)
    t=sync_time()
    for j,block in enumerate(schedule):
        for phase,keys in block:
            for k in keys:
                fn=calls[k]
                if phase in ("wall","write"):
                    if phase=="write":
                        run.scratch.fill_(j+2)
                    torch.cuda.synchronize()
                    start=perf_counter_ns()
                    keep=fn()
                    returned=perf_counter_ns()
                    torch.cuda.synchronize()
                    end=perf_counter_ns()
                    times[phase][k].append((end-start)/1000)
                    times["return" if phase=="wall" else "write_return"][k].append((returned-start)/1000)
                else:
                    ahead=phase=="lead"
                    torch.cuda.synchronize()
                    if ahead:
                        torch.cuda._sleep(CYCLES)
                    a.record()
                    keep=fn()
                    b.record()
                    if ahead:
                        pending[k].append(not a.query())
                    torch.cuda.synchronize()
                    times[phase][k].append(round(a.elapsed_time(b)*1000,6))
                del keep
    run.write("time",samples=times,pending=pending,order=schedule,blocks=BLOCKS,cycles=CYCLES,
              wall_s=sync_time()-t,hw=telemetry())


def evaluate(run,ops,p,r,t):
    q=json.loads(t["params"])
    arg=make(p,q)
    snapshots=tuple(x.clone() for x in arg)
    ref=reference(p,q,arg)
    direct=bind(p,q,arg,ops)
    for a in run.order(direct):
        direct[a]()
    pool,bound,buffers,meta=prepare(p,direct["new"],arg)
    direct.update(pool=pool,bound=bound)
    assert tuple(direct)==DIRECT
    for arm in run.order(direct):
        direct[arm]()
    sync_time()
    replay,out,nodes=capture(run,direct,1)
    # Only original implementations are timed as graphs.
    calls={**direct,**{"g_"+k:replay[k] for k in ("old","aa","new")}}
    assert tuple(calls)==ARMS
    run.write("setup",binding=meta,nodes=nodes)
    def validate(stage):
        audit={}
        for k in run.order(calls):
            if k in ("pool","bound"):
                poison(buffers)
            if k in GRAPH:
                poison(out[k[2:]])
            y=calls[k]()
            if k in GRAPH:
                y=out[k[2:]]
            result=check(p,q,arg,{k:y},ref)[k]
            result["finite"]=all(bool(torch.isfinite(x).all()) for x in y)
            audit[k]=result
        intact=all(exact(a,b) for a,b in zip(arg,snapshots,strict=True))
        ok=intact and all(v["valid"] and v["finite"] for v in audit.values())
        run.write("check",stage=stage,arms=audit,valid=ok,intact=intact)
        return ok
    if not validate("before"):
        return False
    if r==3:
        torch.manual_seed(inputs(p,r)+37)
        snapshots=make(p,q)
        for x,y in zip(arg,snapshots,strict=True):
            x.copy_(y)
        ref=reference(p,q,arg)
        return validate("changed")
    measure(run,calls,p,r,t["index"])
    return validate("after")


@torch.inference_mode()
def main(p,r,path):
    assert r!=3 or path.resolve()!=ROOT.resolve()
    verify()
    menu=plan(p,r)
    with session(path/f"{p}-{r}.jsonl.gz",seed(p,r),[str(HERE/n) for n in FILES]) as run:
        ops,manifest=bindings(p)
        run.write("configuration",pr=p,run=r,smoke=r==3,inputs=inputs(p,r),sources=manifest,
                  indices=[v["index"] for v in menu],scratch=run.scratch.numel()*run.scratch.element_size())
        failures=[]
        for pos,t in enumerate(menu):
            i=t["index"]
            run.tags=dict(pr=p,run=r,pos=pos,index=i)
            gc.collect()
            torch.cuda.empty_cache()
            print("start",p,r,pos+1,len(menu),i,flush=True)
            start=sync_time()
            torch.manual_seed(inputs(p,r))
            run.write("open",case=t)
            valid=evaluate(run,ops,p,r,t)
            run.write("close",valid=valid,seconds=sync_time()-start,hw=telemetry())
            if not valid:
                failures.append(i)
                print("invalid",p,r,i,flush=True)
            run.tags={}
        run.write("complete",failures=failures)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",type=int,required=True,choices=PRS)
    parser.add_argument("--run",type=int,required=True,choices=range(4))
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    main(a.pr,a.run,a.out)
