"""Separate the measurement clock from the choice of execution in NF4 models."""
from argparse import ArgumentParser
from functools import partial
import gc
from pathlib import Path
from time import perf_counter

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import compare,session,sync_time,telemetry
from .bnb_pair import load_both
from .bnb_scope import FILES,System,update
from .build import HERE
from .clock_design import (ARMS,COUNT,CYCLES,FOLDER,PRE,SETTINGS,SYSTEMS,TASK,
                           path,schedule,seed,work)
from .clock_inputs import batch,cells,requests
from .decode_step import Step
from .lm_scope import Prefill
from .site_assets import language_model,model_info

SOURCES=(*FILES,"FORWARD_CLOCK.md","clock_design.py","clock_documents.csv",
         "clock_inputs.py","forward_clock.py","clock_suite.py")


def local(sys):
    """Check each unique projection on the old activation in this document."""
    rows=[]
    for node in sys.signatures:
        key=node["sites"][0]
        x=sys.inputs[key]
        ref=torch.nn.functional.linear(x,sys.reconstruct(key,"old"),sys.modules[key].bias)
        old=sys.projection(key,"old",x)
        new=sys.projection(key,"new",x)
        rows.append(dict(site=key,pair=compare(new,old),old=compare(old,ref),new=compare(new,ref)))
    return rows


def baselines(sys,step,ids,plans):
    dynamic,y=update(step,ids,sys)
    ref={"old":y.clone()}
    checks=local(sys)
    for a in ("aa","new"):
        step.poison()
        ref[a]=sys.forward(step,plans[a]).clone()
    b=ref["new"]
    return ref,dict(local=checks,dynamic=compare(y,dynamic),duplicate=compare(ref["aa"],y),
                    pair=compare(b,y),same_top1=int((y.argmax(-1)==b.argmax(-1)).sum()),
                    predictions=y.size(0))


def sample(fn,events,delay):
    """Both clocks see a single invocation, with no result checks or patch cost."""
    start,end=events
    sync_time()
    if delay=="lead":
        torch.cuda._sleep(CYCLES)
    wall=perf_counter()
    start.record()
    t=perf_counter()
    out=fn()
    submitted=perf_counter()
    end.record()
    pending=not start.query() if delay=="lead" else None
    stop=sync_time()
    return out,dict(wall=(stop-wall)*1e6,submit=(submitted-t)*1e6,
                    event=start.elapsed_time(end)*1e3,pending=pending)


def measure(run,sys,h,inputs):
    p,m,r=[run.tags[k] for k in ("pr","model","run")]
    step=Prefill(sys.net,inputs[0]) if h==128 else Step(sys.net,inputs[0])
    with sys.replaced({}):
        step.update(inputs[0])
    x=sys.trace(step)
    assert len(sys.order)==COUNT[m]
    plans={"old":x["old"],"aa":x["aa"],"new":x["all"]}
    run.write("trace",order=sys.order,signatures=sys.signatures)
    graphs=run.capture({a:partial(sys.forward,step,plans[a]) for a in ARMS},"full")
    def replay(a):
        call,out=graphs[a]
        def fire():
            call()
            return out
        return fire
    calls={a:replay(a) for a in ARMS}
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for ev in events:
        ev.record()
    sync_time()
    for j,(ids,blocks) in enumerate(zip(inputs,schedule(p,m,r,h),strict=True)):
        ref,stats=baselines(sys,step,ids,plans)
        # Start every replay with the updated prefix and poison just the final slot.
        for a in run.order(ARMS):
            step.poison()
            assert torch.equal(calls[a](),ref[a])
        run.write("validation",request=j,**stats)
        for i,order in enumerate(blocks):
            samples=[]
            for delay,entry,a in order:
                step.poison()
                if entry=="eager":
                    with sys.replaced(plans[a]):
                        y,s=sample(step,events,delay)
                else:
                    y,s=sample(calls[a],events,delay)
                s["exact"]=torch.equal(y,ref[a])
                samples.append(s)
            run.write("block",request=j,block=i,order=order,samples=samples,hw=telemetry())
    run.write("complete",peak_bytes=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(p,m,r,folder):
    assert (p,m) in SETTINGS
    with session(path(folder,p,m,r),seed(p,m,r),[str(HERE/f) for f in SOURCES]) as run:
        libs,metadata=load_both(p)
        net=language_model(m,torch.float16).cuda()
        buf=requests(m,r)
        run.tags=dict(pr=p,model=m,run=r)
        run.write("configuration",libraries=metadata,weights=model_info(m),ids=cells(r),
                  task=TASK,archive=HASHES["data.zip"],cycles=CYCLES,smoke=(r==3))
        sys=System(net,libs,p)
        run.write("packed",n=len(sys.modules),equal=True)
        for h in work(p,m,r):
            print("start",p,m,r,h,flush=True)
            torch.cuda.reset_peak_memory_stats()
            run.tags["shape"]=h
            measure(run,sys,h,batch(buf,h))
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",type=int,required=True,choices=SYSTEMS)
    parser.add_argument("--model",required=True,choices=COUNT)
    parser.add_argument("--run",type=int,required=True,choices=range(4))
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    main(a.pr,a.model,a.run,a.out or (PRE if a.run==3 else FOLDER))
