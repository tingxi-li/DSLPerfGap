"""Localize the historical context path with launch-time interventions on #16828."""
import argparse
from contextlib import ExitStack,contextmanager
from functools import partial,lru_cache
import gc
import hashlib
import inspect
import math
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import compare,session,telemetry
from . import attention_scope as scope
from .build import HERE,RESULTS
from .kv_git import Git,HistoricalPages
from .kv_git_build import BEFORE,AFTER
from .site_assets import language_model,model_info,text_rows

FILES=("prefill.py","PREFILL.md","kv_git.py","kv_git_build.py","native_build.py","CACHE.md","locked.sh")
OVERRIDE={"u1":{"num_unroll_cache":1},"u2":{"num_unroll_cache":2},
          "w8":{"num_warps":8},"m64":{"BLOCK_M":64},"m32":{"BLOCK_M":32},
          "m16":{"BLOCK_M":16},"m64u1":{"BLOCK_M":64,"num_unroll_cache":1}}
LOCAL=("old","aa","new","hybrid","value",*OVERRIDE)
MODEL=("old","aa","new","hybrid","m64","u1","m64u1")


def grid():
    for h in (16,32):
        for ratio in (1,2,8):
            for d in (64,128):
                for length in (512,2048):
                    for chunk in (1,2,128):
                        yield h,h//ratio,d,length,chunk


def version(arm):
    return "old" if arm in OVERRIDE or arm=="aa" else arm


@lru_cache(maxsize=None)
def resources(code):
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"unit.cubin"
        path.write_bytes(code)
        usage=subprocess.check_output(["cuobjdump","--dump-resource-usage",path],text=True)
        sass=subprocess.check_output(["cuobjdump","--dump-sass",path],text=True)
    reg,stack=re.search(r"REG:(\d+)\s+STACK:(\d+)",usage).groups()
    inst=re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_]*)(?:\.|\s|;)",sass)
    assert len(inst)>0
    return dict(cubin=hashlib.sha256(code).hexdigest(),registers=int(reg),stack=int(stack),
                instructions=len(inst),ldl=inst.count("LDL"),stl=inst.count("STL"),
                mma=sum(x.endswith("MMA") for x in inst))


class Probe:
    def __init__(self,kernel,overrides,seen):
        self.kernel,self.override,self.seen=kernel,overrides,seen

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            if self.override:
                assert (kwargs["BLOCK_M"],kwargs["BLOCK_N"],kwargs["num_unroll_cache"],
                        kwargs["num_warps"])==(128,64,4,4)
                kwargs.update(self.override)
            compiled=self.kernel[grid](*args,**kwargs)
            if self.seen is not None:
                md=compiled.metadata
                usage=resources(compiled.asm["cubin"])
                shape=grid(kwargs) if callable(grid) else grid
                self.seen.append(dict(kernel=self.kernel.__name__,warps=md.num_warps,shared=md.shared,
                                       grid=list(shape),regs=compiled.n_regs,spills=compiled.n_spills,
                                       **usage,**{k:kwargs.get(k) for k in
                                               ("BLOCK_M","BLOCK_N","num_unroll_cache","BLOCK_Q")}))
            return compiled
        return launch


@contextmanager
def instrumentation(git,arm,seen=None):
    with ExitStack() as ctx:
        for fn,key in ((git.context,"_fwd_kernel"),(git.old,"kernel_paged_attention_2d"),
                       (git.new,"kernel_unified_attention_2d")):
            override=OVERRIDE.get(arm) if fn is git.context else None
            if override or seen is not None:
                ns=inspect.unwrap(fn).__globals__
                ctx.enter_context(patch.dict(ns,{key:Probe(ns[key],override,seen)}))
        yield


def point(run,git,buffers,dims):
    h,kv,d,t,c=dims
    run.tags.update(heads=h,kv_heads=kv,d=d,length=t,chunk=c)
    q=buffers[0][-c:,:h,:d].contiguous()
    k,v=(x[:t,:kv,:d].contiguous() for x in buffers[1:])
    model=NS(dtype=q.dtype,config=NS(num_hidden_layers=1,num_key_value_heads=kv,num_attention_heads=h),
             model=NS(layers=[NS(self_attn=NS(head_dim=d))]))
    cache=HistoricalPages(model,t,c,git=git)
    cache.load([(k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0))])
    keys,values=(x.float().transpose(0,1).repeat_interleave(h//kv,dim=0) for x in (k,v))
    scores=(q.float().transpose(0,1)@keys.transpose(1,2))*d**-.5
    scores.masked_fill_(torch.ones(c,t,device=q.device,dtype=torch.bool).triu(t-c+1),-math.inf)
    ref=(scores.softmax(-1)@values).transpose(0,1)

    def apply(arm,trace=None):
        with instrumentation(git,arm,trace):
            return cache.invoke(git.operators,0,version(arm),q,k[-c:],v[-c:],False)

    for arm in LOCAL:
        trace=[]
        y=apply(arm,trace)
        assert len(trace)==1+int(c>1 and arm not in ("new","hybrid")), (arm,c,trace)
        run.write("static",arm=arm,compiled=trace,valid=bool(torch.isfinite(y).all()))
    graphs=run.capture({a:partial(apply,a) for a in LOCAL},"read")
    checks={}
    for fn,y in graphs.values():
        y.fill_(float("nan"))
        fn()
    for arm,(_,y) in graphs.items():
        parent="new" if arm in ("new","hybrid") else "old"
        score=compare(y.float(),ref)
        exact=torch.equal(y,graphs[parent][1])
        passes=score["finite"] and score["rel_l2"]<=.002 and (exact or arm in OVERRIDE)
        run.write("check",arm=arm,phase="read",passed=passes,exact=exact,reference=score)
        checks[arm]=passes
    for prep in run.order(("evict","repeat")):
        run.bench({k:f for k,(f,_) in graphs.items()},"read",prep=prep,blocks=31,valid=all(checks.values()))
    print("done",dims,all(checks.values()),flush=True)


def model_case(run,git,net,requests,chunk):
    t=2048
    run.tags.update(length=t,chunk=chunk)
    pos=torch.arange(t-chunk,t,device="cuda")
    mask=(torch.arange(t,device="cuda")[None]<=pos[:,None])[None,None]
    cache=HistoricalPages(net,t,chunk,git=git)
    first=requests[0].cuda()
    tokens=first[:,-chunk:].clone()
    sample,_,history=scope.reference(net,first,chunk,())
    cache.load(history)
    del history

    def forward(arm):
        with instrumentation(git,arm):
            return scope.forward(net,tokens,pos,mask,cache,git.operators,[version(arm)]*cache.n)

    graphs=run.capture({a:partial(forward,a) for a in MODEL},"full")
    for j,batch in enumerate(requests):
        x=batch.cuda()
        tokens.copy_(x[:,-chunk:])
        _,ref,history=scope.reference(net,x,chunk,())
        cache.load(history)
        del history
        for fn,y in graphs.values():
            cache.clear_suffix()
            fn()
        for arm,(fn,y) in graphs.items():
            parent=graphs["new"][1] if arm=="hybrid" else graphs["old"][1] if arm=="aa" else None
            scope.check(run,"full",j,arm,y,ref,parent,graphs["old"][1])
        run.bench({a:f for a,(f,_) in graphs.items()},"full",blocks=11,request=j)
    print("done",run.tags,flush=True)


@torch.inference_mode()
def main(args):
    seed=97513+args.run*357241+("grid","q25_3","tiny").index(args.model)*31001
    path=args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/f) for f in FILES]+scope.CODE) as run:
        git=Git()
        run.tags=dict(pr=16828,model=args.model,run=args.run)
        run.write("configuration",before=BEFORE,after=AFTER,hashes=git.hashes,smoke=args.smoke)
        if args.model=="grid":
            buffers=[torch.randn(n,32,128,device="cuda",dtype=torch.float16) for n in (128,2048,2048)]
            cases=list(grid())
            if args.smoke:
                cases=[(16,2,128,2048,2),(32,4,64,512,128),(16,2,64,512,1)]
            for case in run.order(cases):
                point(run,git,buffers,case)
        else:
            net=language_model(args.model,torch.float16).cuda()
            labels,batches=text_rows(args.model,args.run,1 if args.smoke else 6,1,2048,reserve=32,stride=8)
            run.write("documents",metadata=model_info(args.model),sha=HASHES["data.zip"],documents=labels)
            for c in run.order((2,) if args.smoke else (1,2,128)):
                model_case(run,git,net,batches,c)
                gc.collect()
                torch.cuda.empty_cache()
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,choices=("grid","tiny","q25_3"))
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--out",type=Path,default=RESULTS/"prefill")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
