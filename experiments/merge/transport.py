"""Run all released inputs of the six confirmed losses against Git code."""
import argparse
import ast
import gc
from functools import partial
import math
import os
from pathlib import Path
import random
from types import FunctionType, SimpleNamespace

import numpy as np
import torch
import tvm_ffi

from experiments.pilot.assets import digest, REV
from experiments.pilot.common import session, sync_time, telemetry
from experiments.pilot.external import clean, WORKER_REV
from . import cohort
from .build import HERE, CACHE, RESULTS, ENTRIES, entries, setup
from .design import read
from .transport_design import TASK, ARMS, CHECKS, SMOKE, seed, order

FILES=cohort.FILES+("TRANSPORT.md","transport_build.py","transport_design.py","transport.py",
                    "host_build.py","group.py","fi_build.py","air_build.py","kv_git.py",
                    "kv_git_build.py","native_build.py","int4_build.py","int4_pair.py",
                    "moe_pair.py","moe_build.py","gems_loader.py","lineage_loader.py")


def rebind(fn,**kwargs):
    assert set(kwargs)<=set(fn.__code__.co_names)
    return FunctionType(fn.__code__,{**fn.__globals__,**kwargs},fn.__name__,fn.__defaults__,fn.__closure__)


def routing():
    from .transport_build import OUT,FILE,PREV,SHA,PYTHON,source
    import json
    row,=[x for x in read(RESULTS/"transport_binary.csv") if int(x["original"])]
    assert digest(OUT/FILE)==row["binary"]
    torch.ops.load_library(str(OUT/FILE))
    hashes=json.loads(row["inputs"])

    def apply(rev):
        text=source(PYTHON,rev)
        from hashlib import sha256
        assert sha256(text.encode()).hexdigest()==hashes[PYTHON if rev==SHA else rev+":"+PYTHON]
        cls,=[x for x in ast.parse(text).body if isinstance(x,ast.ClassDef) and x.name=="DefaultMoeRoutingMethod"]
        method,=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="apply"]
        ns={"torch":torch}
        exec(compile(ast.Module(body=[method],type_ignores=[]),PYTHON,"exec"),ns)
        fn=ns["apply"]
        def call(*,router_logits,top_k):
            assert router_logits.shape[1]<=128 and top_k<=8
            return fn(SimpleNamespace(top_k=top_k,force_enable_pytorch_op=False),router_logits)
        return call
    return apply(PREV),apply(SHA),PREV,SHA,dict(binary=row["binary"],inputs=hashes)


def pair(i,task,cpu=False):
    if i==8:
        return routing()
    if i==41:
        from .air_build import Air,PARENT,MERGE
        api=Air()
        def call(arm,*,probs,top_p):
            return api.apply(arm,probs,top_p)
        return partial(call,"old"),partial(call,"new"),PARENT,MERGE,api.hashes
    if i==56:
        from .group import load_api,OLD,NEW
        f,_,hashes=load_api()
        def call(arm,**x):
            y,_,mu,inv,_=f[arm](**x)
            return y,mu,inv
        return partial(call,"old"),partial(call,"new"),OLD,NEW,hashes
    if i==106:
        from .int4_pair import Int4
        from .int4_build import SHA,identity
        api=Int4("old","NVIDIA A100-SXM4-40GB" if cpu else None)
        prior=rebind(task["old"],fused_moe_kernel_gptq_awq=api.ns["fused_moe_kernel_gptq_awq"])
        merged=rebind(task["new"],_get_module=lambda:api.ops)
        return prior,merged,SHA["old"],SHA["new"],identity()
    if i==111:
        from .kv_git import Git,BEFORE,AFTER
        g=Git(cpu=cpu)
        prior=rebind(task["old"],chunked_prefill_paged_decode=partial(g.old,kv_cache_dtype="auto"))
        merged=rebind(task["new"],unified_attention=g.new)
        return prior,merged,BEFORE,AFTER,g.hashes
    assert i==116
    from .native_build import load_one,records,ROOT
    versions=records()[20331]
    def load(which,arm):
        mod=SimpleNamespace(dynamic_scaled_int8_quant=load_one(20331,which))
        return rebind(task[arm],_module=lambda:mod)
    hashes={k:digest(Path((ROOT/("nx_20331_"+k)/"so.txt").read_text())) for k in ("before","after")}
    return load("before","old"),load("after","new"),versions["before"],versions["after"],hashes


def inspect_pair(i,cpu=False):
    util,infra,task,extra=cohort.load_case(i)
    assert extra is None
    prior,merged,before,after,hashes=pair(i,task,cpu=cpu)
    meta,=[r for r in read(HERE/"merges.csv") if int(r["id"])==i]
    assert meta["merge_commit_sha"]==after
    from .native_build import git
    project=meta["url"].split("/")[4]
    assert git(project,"rev-parse",after+"^1").strip()==before
    funcs=dict(**task,prior=prior,merged=merged,aa=prior)
    assert tuple(funcs)==ARMS
    return util,infra,funcs,dict(before=before,after=after,inputs=hashes)


def measure(log,util,w,generate,funcs,base,smoke):
    blocks,checks=(2,2) if smoke else (31,10)
    rng=random.Random(base+578)
    orders=[]
    times={a:[] for a in funcs}
    records={c:[] for c in CHECKS}
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    b.record()
    for j in range(-3,blocks):
        random.seed(base+j)
        np.random.seed(base+j)
        torch.manual_seed(base+j)
        x=generate(w,device="cuda")
        check=0<=j<checks
        out={}
        seq=list(funcs)
        rng.shuffle(seq)
        if j>=0:
            orders.append(seq)
        for step,arm in enumerate(seq):
            args=x if step+1==len(seq) else util.clone_args(x)
            if j<0:
                result=util.invoke(funcs[arm],args)
                torch.cuda.synchronize()
            else:
                torch.cuda._sleep(1_000_000)
                log.scratch.fill_(j)
                a.record()
                result=util.invoke(funcs[arm],args)
                b.record()
                b.synchronize()
                us=a.elapsed_time(b)*1e3
                if not math.isfinite(us) or us<=0:
                    raise ValueError(f"invalid event time {us}")
                times[arm].append(round(us,6))
            if check:
                out[arm]=result
            del result,args
        del x
        if check:
            for c,(u,v) in CHECKS.items():
                records[c].append(clean(cohort.chunk_check(util,out[u],out[v])))
        del out
    for c,tests in records.items():
        log.write("check",comparison=c,tests=tests,valid=all(t["passed"] for t in tests))
    log.write("time",seed=base,samples=times,order=orders,hw=telemetry())


def run(args):
    i,r=args.id,args.run
    setup(i)
    if args.cpu:
        _,_,_,info=inspect_pair(i,cpu=True)
        print("Ready",i,info["before"],info["after"])
        return
    assert os.environ.get("CUDA_LAUNCH_BLOCKING") is None
    assert not args.smoke or args.out.resolve()!=(RESULTS/"transport").resolve()
    path=args.out/f"{i}-{r}.jsonl.gz"
    folder=ENTRIES/entries()[i]
    selected=order(i,r)
    if args.smoke:
        selected=[x for x in selected if int(x["index"]) in SMOKE[i]]
    with session(path,seed(i,r),cohort.links(FILES)) as log, torch.cuda.stream(
            torch.cuda.default_stream()),tvm_ffi.use_torch_stream():
        log.tags=dict(id=i,pr=TASK[i],run=r)
        assert torch.cuda.get_device_capability()==(8,0)
        log.write("task",rev=REV,harness=WORKER_REV,smoke=args.smoke,
                  upstream={p.name:digest(p) for p in folder.glob("*.py")},
                  schedule=[int(x["index"]) for x in selected])
        util,infra,funcs,info=inspect_pair(i)
        log.write("loaded",**info,hw=telemetry())
        for item in selected:
            number=int(item["index"])
            w=infra.FULL_WORKLOADS[number]
            assert w.name==item["name"]
            log.tags.update(index=number,workload=w.name)
            print(log.tags,flush=True)
            torch.cuda.reset_peak_memory_stats()
            start=sync_time()
            measure(log,util,w,infra.generate_inputs,funcs,seed(i,r)+1000*number,args.smoke)
            gc.collect()
            torch.cuda.empty_cache()
            log.write("cost",elapsed_s=sync_time()-start,allocated=torch.cuda.max_memory_allocated(),hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--id",type=int,choices=TASK,required=True)
    p.add_argument("--run",type=int,choices=[0,1,2],required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"transport")
    run(p.parse_args())
