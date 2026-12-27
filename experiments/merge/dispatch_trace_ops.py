"""R. Whole-record receipts and separate single-call allocation measurements."""
from collections import Counter
import json

import torch

from experiments.pilot.common import sync_time
from .dispatch_trace_design import ARMS
from .driver_graph import launches


def peak_layers(run,ops,ids,experts,watermark):
    # Direct calls only. Inputs and module initialization already exist.
    layers=len(ids)
    for layer in (0,layers-1):
        x=ids[layer]
        for k in run.order(ARMS):
            for _ in range(3):
                ops[k](x,experts)
            sync_time()
            watermark[0]=max(watermark[0],torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            families=("allocated_bytes","requested_bytes")
            s=torch.cuda.memory_stats()
            out=ops[k](x,experts)
            sync_time()
            end=torch.cuda.memory_stats()
            alloc={}
            for bucket in families:
                prefix=bucket+".all."
                before=s[prefix+"current"]
                assert s[prefix+"peak"]==before
                alloc[bucket]=dict(start=before,peak=end[prefix+"peak"]-before,
                                   kept=end[prefix+"current"]-before,
                                   allocated=end[prefix+"allocated"]-s[prefix+"allocated"])
            run.write("memory",arm=k,layer=layer,byte_counts=alloc,
                      returned=sum(y.numel()*y.element_size() for y in out))
            del out


def graph(fn,ids,e):
    x=ids.unbind()
    def call():
        return [fn(t,e) for t in x]
    call()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    outputs=call()
    g.capture_end()
    g.instantiate()
    counts=Counter(json.dumps(v,sort_keys=True,separators=(",",":")) for v in launches(g))
    schema=[dict(node=json.loads(k),count=v) for k,v in sorted(counts.items())]
    parts=list(zip(*outputs,strict=True))
    assert len(parts)==3 and all(t.dtype==torch.long for z in parts for t in z)
    return g.replay,parts,schema


def examine(ids,seen,e):
    # Every step and layer, without interpreting unstable order within a segment.
    order,start,end=seen
    flat=ids.flatten(-2)
    t,l,n=flat.shape
    assert order.shape==flat.shape and start.shape==end.shape==(t,l,e)
    counts=torch.zeros_like(start).scatter_add_(-1,flat,torch.ones_like(flat))
    right=counts.cumsum(-1)
    ok={"permutation":bool((order.sort(-1).values==torch.arange(n,device=order.device)).all()),
        "lengths":torch.equal(end-start,counts),
        "bounds":bool(((start>=0)&(end<=n)&((counts==0)|(right==end))).all()),
        "segments":False}
    if ok["permutation"]:
        ordered=flat.gather(-1,order)
        ok["segments"]=bool((ordered[...,1:]>=ordered[...,:-1]).all())
    return ok


def receipts(run,x,target,e,methods,outputs,when):
    t,l,n,h=x.shape
    reference=None
    checks={}
    for k in run.order(ARMS):
        stacks=[torch.empty((t,l,width),dtype=torch.long,device=x.device) for width in (n*h,e,e)]
        for i,data in enumerate(x.unbind()):
            target.copy_(data)
            methods[k]()
            for buf,parts in zip(stacks,outputs[k],strict=True):
                torch.stack(parts,out=buf[i])
        result=examine(x,stacks,e)
        # Also retain a descriptive within-expert permutation comparison to
        # another arm. Mismatches of this order alone are explicitly allowed.
        if reference is None:
            reference=(k,stacks[0].clone())
        result.update(compare_to=reference[0],different=int((stacks[0]!=reference[1]).sum()))
        checks[k]=result
        del stacks
    passed=all(all(v[k] for k in ("permutation","lengths","bounds","segments")) for v in checks.values())
    run.write("check",when=when,checks=checks,passed=passed,calls=t*l,assignments=t*l*n*h)
    return passed
