"""J4. Timer granularity, repeated access and valid causal controls on two J regressions."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import ctypes as ct
from functools import lru_cache,partial
import hashlib
import json
from math import prod
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .design import read
from .granule_build import ARMS,MANIFEST,PRIOR,binary,digest
from .granule_design import MODES,ROTATION,draws,schedule,seed,state,verify
from .ggml import launches
from .ort import PARAMS,fields,launch,tensors

FILES=("GRANULE.md","granule.py","granule_design.py","granule_grid.csv","granule_build.py",
       "ort.py","ort_build.py","ort_design.py","ort_bind.py","ort_common.cuh","ort_entry.cuh",
       "ggml.py","graph_nodes.py","locked.sh")


def builds():
    original=[dict(pr=x["pr"],arm=x["side"],arch=x["arch"],compiled=x["compiled"],source=x["source"],
                   command=x["command"],base=x["source"]) for x in read(RESULTS/PRIOR) if int(x["pr"]) in ARMS]
    entries=original+read(RESULTS/MANIFEST)
    assert len(entries)==8
    for z in entries:
        assert digest(binary(int(z["pr"]),z["arm"]).read_bytes())==z["compiled"]
        assert z["arch"]=="".join(map(str,torch.cuda.get_device_capability()))
    return entries


@lru_cache(maxsize=None)
def load(pr,arm):
    obj=ct.CDLL(str(binary(pr,arm)),mode=ct.RTLD_LOCAL)
    obj.ort_setup.argtypes=[ct.POINTER(ct.c_void_p),ct.POINTER(PARAMS)]
    obj.ort_setup.restype=ct.c_void_p
    obj.ort_launch.argtypes=[ct.c_void_p,ct.c_void_p]
    obj.ort_launch.restype=ct.c_int
    obj.ort_destroy.argtypes=[ct.c_void_p]
    obj.ort_destroy.restype=None
    return obj


def materialize(p,device="cuda"):
    if p["src"]=="shape":
        # Both axes have legal values, and the two widths share all bits of the value.
        x=p["shape"]
        axis,width=p["opt"]
        a=torch.rand(x,dtype=torch.float32,device=device)
        if p["dist"]=="joint":
            ids=torch.randint(min(x),x,device=device)
        else:
            assert p["dist"]=="ordered"
            ids=torch.arange(x[axis],device=device).view((-1,1) if axis==0 else (1,-1)).expand(x).contiguous()
        ref=torch.gather(a,axis,ids)
        if p["dist"]=="ordered":
            assert torch.equal(ref,a)
        return [a,ids.int() if width==4 else ids],ref
    inputs,(out,)=tensors(p,device)
    return inputs,out


def hash_tensor(t):
    raw=t.flatten()[:2**19]
    if t.dtype==torch.int32:
        raw=raw.to(torch.int64)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def bank(t,guards):
    # One guard on each side of every slot. Pad each row to a multiple of
    # 256 elements so the original and all rotated buffers have equal alignment.
    n=t.numel()
    stride=(n+255)//256*256+512
    raw=torch.full((ROTATION,stride),25,dtype=t.dtype,device=t.device)
    guards.extend([raw[:,:256],raw[:,256+n:]])
    result=raw[:,256:256+n].view(ROTATION,*t.shape)
    assert result[0].is_contiguous() and result[0].data_ptr()%256==0
    return result


def prepare(stack,p,arm,bufs):
    side="old" if arm in ("old","aa") else "new"
    args=PARAMS()
    for j,s in enumerate(fields(p,side,side)):
        args[j][0]=len(s)
        for k,v in enumerate(s):
            args[j][1+k]=v
    ptrs=(ct.c_void_p*len(bufs))(*(x.data_ptr() for x in bufs))
    lib=load(p["pr"],arm)
    handle=lib.ort_setup(ptrs,ct.byref(args))
    assert handle
    stack.callback(lib.ort_destroy,handle)
    return partial(launch,lib,handle,torch.cuda.current_stream().cuda_stream)


def graph(fn,distinct,calls):
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    for j in range(calls):
        fn[j%distinct]()
    g.capture_end()
    g.instantiate()
    # CUDA does not promise a topological order from cudaGraphGetNodes.
    encoded=Counter(json.dumps(x,sort_keys=True) for x in launches(g))
    return g.replay,[dict(count=count,**json.loads(x)) for x,count in sorted(encoded.items())]


def measure(run,p,stack,r,smoke):
    t0=sync_time()
    seed_input=draws(r,p)
    torch.manual_seed(seed_input)
    originals,ref=materialize(p)
    guards=[]
    shared=[bank(t,guards).copy_(t) for t in originals]
    arms=ARMS[p["pr"]]
    outputs={a:bank(ref,guards) for a in arms}
    bases=[q[j].data_ptr() for q in (*shared,*outputs.values()) for j in range(ROTATION)]
    assert len(set(bases))==len(bases) and all(a%256==0 for a in bases)
    functions={a:[prepare(stack,p,a,(*[x[k] for x in shared],out[k])) for k in range(ROTATION)]
               for a,out in outputs.items()}
    hashes=[hash_tensor(v) for v in originals]
    run.write("case",params=state(p),input_seed=seed_input,prefix=hashes,out=hash_tensor(ref),
              address_count=len(bases),slots=ROTATION,alignment=256)
    run_order=run.order(MODES)

    def poison():
        for y in outputs.values():
            y.fill_(float("nan"))

    def check(stage,n):
        exact={k:torch.equal(v[:n],ref.expand_as(v[:n])) for k,v in outputs.items()}
        protected=all(bool((v==25).all()) for v in guards)
        intact=all(torch.equal(x,a.expand_as(x)) for x,a in zip(shared,originals,strict=True))
        unused=n==ROTATION or all(v[n:].isnan().all().item() for v in outputs.values())
        ok=all(exact.values()) and protected and intact and unused
        run.write("check",stage=stage,valid=ok,distinct=n,exact=exact,guards=protected,
                  intact=intact,unused=unused)
        assert ok,(p["index"],stage)

    poison()
    for arm in run.order(arms):
        for fn in functions[arm]:
            fn()
    check("initial",ROTATION)
    replays={}
    nodes={}
    sync_time()
    for mode in run_order:
        n,k,_=MODES[mode]
        replay,cmd={},{}
        for arm in run.order(arms):
            replay[arm],cmd[arm]=graph(functions[arm],n,k)
        replays[mode]=replay
        nodes[mode]=cmd
    run.write("setup",commands=nodes,modes=run_order,setup_s=sync_time()-t0)
    for mode in run_order:
        n,k,evict=MODES[mode]
        poison()
        e=replays[mode]
        for arm in run.order(arms):
            e[arm]()
        if not smoke:
            run.bench(e,mode,blocks=31,prep="evict" if evict else None,calls=k,distinct=n)
        check(mode,n)
    run.write("finish",elapsed=sync_time()-t0,hw=telemetry())


@torch.inference_mode()
def main(a):
    verify()
    assert not a.smoke or a.out.resolve()!=(RESULTS/"granule").resolve()
    with session(a.out/f"group-{a.run}.jsonl.gz",seed(a.run),[HERE/name for name in FILES]) as run:
        run.write("configuration",smoke=a.smoke,builds=builds(),slots=ROTATION,modes=MODES)
        cases=schedule(a.run)
        for pos,p in enumerate(cases):
            run.tags=dict(run=a.run,position=pos,index=p["index"],pr=p["pr"])
            with ExitStack() as stack:
                measure(run,p,stack,a.run,a.smoke)
            if not pos%10:
                print("Completed",pos+1,"of",len(cases),flush=True)
        run.tags={}
        run.write("complete",count=len(cases))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"granule")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
