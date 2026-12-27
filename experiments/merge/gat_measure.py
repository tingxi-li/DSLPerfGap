"""P. Keep sparse model inference eager. Trace and choose the site mask outside timing."""
from functools import partial
import inspect
from time import perf_counter_ns
from unittest.mock import patch

import torch
from torch_geometric.index import ptr2index

from experiments.pilot.common import sync_time,telemetry
from .driver_graph import launches
from .gat_design import ROUNDS,arms,counters,mask


def trace(fn,counts):
    log=[]
    def decorate(op):
        def wrapper(x,v,*args,**kwargs):
            caller=inspect.currentframe().f_back
            log.append(dict(caller=caller.f_code.co_name,shape=list(x.shape),dtype=str(x.dtype),
                            known=kwargs.get("output_size"),dim=kwargs.get("dim"),
                            same=torch.equal(v,counts)))
            return op(x,v,*args,**kwargs)
        return wrapper
    with patch.object(torch.Tensor,"repeat_interleave",decorate(torch.Tensor.repeat_interleave)),\
         patch.object(torch,"repeat_interleave",decorate(torch.repeat_interleave)):
        y=fn()
    return log,y


def evaluate(phase,y,ref):
    assert y.shape==ref.shape and y.dtype==ref.dtype
    exact=torch.equal(y,ref)
    if phase in ("index","ptr"):
        return dict(valid=exact,exact=exact,absolute=None,relative=None,flips=None)
    gap=(y-ref).abs()
    scale=float(ref.abs().max())
    absolute=float(gap.max())
    flips=int((y.argmax(-1)!=ref.argmax(-1)).sum()) if phase in ("csr","coo") else None
    valid=bool(torch.allclose(y,ref,atol=2e-4,rtol=2e-4)) and not flips
    return dict(valid=valid,exact=exact,absolute=absolute,relative=absolute/max(scale,1e-6),flips=flips)


def enter(reg,q,phase,k):
    if phase!="index":
        reg.arm(q["n"],q["m"],mask(phase,k))


def leave(reg,phase,k):
    state=reg.disarm() if phase!="index" else None
    assert state==counters(phase,k),(phase,k,state)
    return state


def invoke(reg,q,phase,k,fn):
    enter(reg,q,phase,k)
    try:
        return fn()
    finally:
        leave(reg,phase,k)


def eager(run,q,reg,phase,fn):
    # The two item() calls per softmax repeat in the original PyG path stay in place.
    keys=arms(phase)
    schedule=[run.order(keys) for _ in range(ROUNDS)]
    wall={k:[] for k in keys}
    device={k:[] for k in keys}
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    for _ in range(3):
        for k in run.order(keys):
            invoke(reg,q,phase,k,fn)
    start=sync_time()
    for row in schedule:
        for k in row:
            enter(reg,q,phase,k)
            # Synchronous, warmed request. Destroy the previous output before the next request.
            torch.cuda.synchronize()
            a.record()
            t0=perf_counter_ns()
            y=fn()
            b.record()
            b.synchronize()
            t1=perf_counter_ns()
            leave(reg,phase,k)
            del y
            wall[k].append((t1-t0)/1000)
            device[k].append(round(a.elapsed_time(b)*1000,6))
    run.write("time",phase=phase,order=schedule,samples=wall,device=device,inner=1,
              prep="synchronized",wall_s=sync_time()-start,hw=telemetry())


def isolate(run,q,reg,ops,phase,ptr,ref,smoke):
    n,m=q["n"],q["m"]
    v=ptr.diff()
    cs=v.cumsum(0)
    y=torch.empty_like(ref)
    calls={}
    for k in arms(phase):
        if phase=="ptr":
            calls[k]=partial(ptr2index,ptr,output_size=m)
        else:
            calls[k]=partial(ops["new" if k=="new" else "old"],y,v,cs,[])
    graphs,outputs,meta={},{},{}
    for k in run.order(calls):
        for _ in range(2):
            invoke(reg,q,phase,k,calls[k])
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        out=invoke(reg,q,phase,k,calls[k])
        g.capture_end()
        g.instantiate()
        meta[k]=launches(g)
        outputs[k]=y if out is None else out
        graphs[k]=g.replay
    def quality():
        exact={}
        for k in run.order(calls):
            outputs[k].fill_(-1)
            graphs[k]()
            exact[k]=evaluate(phase,outputs[k],ref)
        return exact

    run.write("setup",phase=phase,nodes=meta)
    pre=quality()
    if not smoke:
        run.bench(graphs,phase,blocks=ROUNDS,prep="evict")
    post=quality()
    run.write("quality",phase=phase,pre=pre,post=post)
    return all(v["valid"] for tests in (pre,post) for v in tests.values())
