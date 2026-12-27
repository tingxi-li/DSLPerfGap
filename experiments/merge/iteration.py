"""Separate removing the host generator from changing the device load mask."""
import argparse
import gc
import inspect
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from experiments.pilot.common import session,telemetry
from experiments.pilot.assets import HASHES
from .build import HERE,RESULTS
from .iteration_design import ARMS,COUNTS,LENGTHS,MODELS,ROWS,WIDTH,crossed,visits
from .lookup import FILES,functions
from .site_assets import language_model,model_info,text_rows

SOURCES=(*FILES,"ITERATION.md","iteration.py","iteration_design.py")
ORIGIN=dict(old="old",new="new",aa="old",drop="old",restore="new")


def probe(guard,ids):
    observed=[]
    old=torch.Tensor.unbind
    def record(self,*args,**kwargs):
        out=old(self,*args,**kwargs)
        observed.append(len(out))
        return out
    with patch.object(torch.Tensor,"unbind",record):
        guard(None,0,ids)
    assert observed==[ids.numel()]
    return observed[0]


def validated(tensor,ref):
    return (tensor.dtype==ref.dtype and tensor.shape==ref.shape and torch.equal(tensor,ref)
            and bool(tensor.isfinite().all().item()))


def direct(log,phase,series,funcs,sources,weight,ids,blocks,net=None):
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in events:
        e.record()
    result={}
    stream=torch.cuda.current_stream()
    expected=torch.index_select(weight,0,ids.view(-1)).view(*ids.shape,weight.shape[-1]) if net is None else (
        net(input_ids=ids,use_cache=False,logits_to_keep=1).logits)
    order=[]
    samples={a:[] for a in ARMS}
    for j in range(-3,blocks):
        seq=log.order(ARMS)
        if j>=0:
            order.append(seq)
        for key in seq:
            def op(values):
                return funcs[key](weight,0,values.view(-1)).view(*values.shape,weight.shape[-1])
            if net is None:
                def call():
                    return op(ids)
            else:
                def call():
                    return net(input_ids=ids,use_cache=False,logits_to_keep=1).logits
            from contextlib import nullcontext
            context=patch.object(net.model.embed_tokens,"forward",op) if net is not None else nullcontext()
            with sources[ORIGIN[key]].selected(),context:
                if series=="queued":
                    torch.cuda._sleep(1_000_000)
                    log.scratch.fill_(j)
                    events[0].record()
                    y=call()
                    events[1].record()
                    events[1].synchronize()
                    dt=events[0].elapsed_time(events[1])*1000.
                else:
                    assert series=="wall"
                    stream.synchronize()
                    t=perf_counter_ns()
                    y=call()
                    stream.synchronize()
                    dt=(perf_counter_ns()-t)/1000.
                if j>=0:
                    assert dt>0
                    samples[key].append(round(dt,6))
                if j in (-1,blocks-1):
                    ok=validated(y,expected)
                    result[key]=result.get(key,True) and ok
                del y
    log.write("check",phase=phase,series=series,success=result,valid=all(result.values()))
    log.write("time",phase=phase,series=series,samples=samples,order=order,hw=telemetry())


def replay(log,funcs,sources,w,ids):
    def run(a):
        with sources[ORIGIN[a]].selected():
            return funcs[a](w,0,ids)
    gs=log.capture({a:lambda a=a:run(a) for a in ARMS},"lookup")
    expected=torch.index_select(w,0,ids)
    check={}
    for a,(f,out) in gs.items():
        f()
        check[a]=validated(out,expected)
    log.write("check",phase="lookup",series="graph",success=check,valid=all(check.values()))
    log.bench({k:x[0] for k,x in gs.items()},"lookup",prep="evict",blocks=31,series="graph")


def grid(log,guard,funcs,sources,smoke):
    w=torch.randn(ROWS,WIDTH,dtype=torch.float16,device="cuda")
    permutation=torch.randperm(ROWS,device="cuda")
    for n in log.order((128,4096) if smoke else COUNTS):
        log.tags.update(length=n,request=0)
        ids=permutation[:n]
        log.write("unbind",observed=probe(guard,ids))
        times=[]
        for j in range(-3,31):
            t=perf_counter_ns()
            guard(w,0,ids)
            dt=(perf_counter_ns()-t)/1000
            if j>=0:
                times.append(dt)
        log.write("generator",us=times)
        for mode in log.order(("wall","queued","graph")):
            if mode=="graph":
                replay(log,funcs,sources,w,ids)
            else:
                direct(log,"lookup",mode,funcs,sources,w,ids,31)
        print(log.tags,flush=True)
        gc.collect()


def models(log,args,funcs,sources):
    net=language_model(args.model,torch.float16).cuda()
    w=net.model.embed_tokens.weight
    labels,batches=text_rows(args.model,args.run,1 if args.smoke else 6,1,2048,reserve=24,stride=24)
    log.write("model_meta",meta=model_info(args.model),documents=labels,text=HASHES["data.zip"])
    for n in log.order((128,) if args.smoke else LENGTHS):
        for j,batch in enumerate(batches):
            ids=batch[:,:n].cuda().clone()
            log.tags.update(length=n,request=j)
            for phase in log.order(("lookup","full")):
                if phase=="lookup":
                    direct(log,"lookup","wall",funcs,sources,w,ids,31)
                else:
                    direct(log,"full","wall",funcs,sources,w,ids,11,net)
            print(log.tags,flush=True)


@torch.inference_mode()
def main(args):
    assert __debug__
    assert not args.smoke or args.out.resolve()!=(RESULTS/"iteration").resolve()
    path=args.out/f"{args.model}-{args.run}.jsonl.gz"
    seed=135818+10000*args.run+MODELS.index(args.model)*1000
    with session(path,seed,[str(HERE/f) for f in SOURCES]) as log:
        row,hashes,_,sources=functions(1046)
        log.tags=dict(pr=1046,model=args.model,run=args.run)
        guard,funcs=crossed(sources["old"].mod.index_select,sources["new"].mod.index_select)
        log.write("configuration",git=row,hashes=hashes,smoke=args.smoke,probe=visits(guard),
                  iterator=inspect.getsource(torch.Tensor.__iter__).strip().splitlines()[-1])
        if args.model=="grid":
            grid(log,guard,funcs,sources,args.smoke)
        else:
            models(log,args,funcs,sources)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"iteration")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
