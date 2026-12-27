"""Paired steady-state measurement of the historical row operators."""
from argparse import ArgumentParser
import ctypes as ct
from functools import lru_cache, partial
import json
from pathlib import Path
import torch

from experiments.pilot.common import session, sync_time, telemetry
from .build import HERE, RESULTS
from .ggml_build import folder, digest
from .ggml_design import inputs, phases
from .ggml_frame import CASES, revisions
from .graph_nodes import runtime, checked


FILES=("ggml.py","ggml_build.py","ggml_call.cu","ggml_design.py","ggml_frame.py",
       "ggml_revisions.csv","ggml_inputs.csv","ggml_origins.csv","GGML.md",
       "graph_nodes.py","design.py","locked.sh","GGML_AMENDMENT.md")
SHAPES=(10441,18930,28713)
ARMS=("old","aa","new")


@lru_cache(maxsize=None)
def library(pr,side):
    d=folder(pr,side)
    lib=d/"row.so"
    meta=json.loads((d/"meta.json").read_text())
    assert meta["sha"]==revisions()[pr][side] and digest(lib.read_bytes())==meta["library"]
    fn=ct.CDLL(str(lib),mode=ct.RTLD_LOCAL).merge_ggml_call
    fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*6
    fn.restype=None
    return fn,meta


class Parameters(ct.Structure):
    _fields_=[("func",ct.c_void_p),("grid",ct.c_uint*3),("block",ct.c_uint*3),
              ("shared",ct.c_uint),("args",ct.c_void_p),("extra",ct.c_void_p)]


def launches(graph):
    cd=runtime()
    cd.cudaGraphKernelNodeGetParams.argtypes=[ct.c_void_p,ct.POINTER(Parameters)]
    cd.cudaFuncGetName.argtypes=[ct.POINTER(ct.c_char_p),ct.c_void_p]
    handle=graph.raw_cuda_graph()
    n=ct.c_size_t()
    checked(cd.cudaGraphGetNodes(handle,None,ct.byref(n)))
    nodes=(ct.c_void_p*n.value)()
    checked(cd.cudaGraphGetNodes(handle,nodes,ct.byref(n)))
    result=[]
    for node in nodes:
        kind=ct.c_int()
        checked(cd.cudaGraphNodeGetType(node,ct.byref(kind)))
        info=dict(kind=kind.value)
        if not kind.value:
            params=Parameters()
            checked(cd.cudaGraphKernelNodeGetParams(node,ct.byref(params)))
            text=ct.c_char_p()
            rc=cd.cudaFuncGetName(ct.byref(text),params.func)
            if rc:
                cd.cudaGetLastError()
            info.update(kernel=(text.value or b"").decode(),status=rc,grid=list(params.grid),
                        block=list(params.block),shared=params.shared)
        result.append(info)
    assert result and any(not r["kind"] for r in result)
    return result


def tensors(pr,p,device="cuda"):
    n,m,y,z,s,k=(p[q] for q in ("n","m","y","z","stride","k"))
    rows=m*y*z
    second=None
    if pr in SHAPES:
        # Build a random ordering with distinct keys. The reference is known by construction.
        ordering=torch.rand(rows,n,device=device).argsort(dim=1)
        keys=torch.arange(n,device=device,dtype=torch.float32)-float(n//2)
        raw=torch.empty(rows,n,device=device).scatter_(1,ordering,keys.expand(rows,-1))
        if pr==10441:
            ref=ordering[:,-1:].to(torch.int32)
        elif pr==18930:
            ref=ordering.to(torch.int32)
        else:
            ref=ordering[:,-k:].to(torch.int32)
        return raw,second,ref
    if pr==25929:
        raw=torch.randn(rows,n,device=device)
        second=torch.randint(m,(k,),device=device,dtype=torch.int32)
        if p["dist"]=="constant":
            second.fill_(int(second[0]))
        return raw,second,raw.index_select(0,second.long())
    if pr in (15132,18343,18362):
        # Positive FP32 inputs keep the probability scan and the sum well-conditioned.
        x=torch.rand(rows,n,device=device)
        assert s==1
        raw=x
        ref=x.double().sum(1,keepdim=True) if pr==15132 else x.double().cumsum(1)
        return raw,second,ref.float()
    if pr in (15715,33137):
        raw=torch.randn(rows,n,device=device)
        if pr==33137:
            raw=raw.bfloat16()
        gold=raw.double()
        gold=gold*torch.rsqrt(gold.square().mean(1,keepdim=True)+1e-5)
        if k==1:
            second=torch.randn(n,device=device)
            gold.mul_(second.double())
        return raw,second,gold.to(raw.dtype)
    raise ValueError(pr)


def canon(pr,out):
    return out.sort(1).values if pr==28713 else out


def compare(pr,output,gold):
    a=canon(pr,output)
    b=canon(pr,gold)
    if pr in (*SHAPES,25929):
        return dict(wrong=int(a.ne(b).sum()),exact=torch.equal(a,b),raw_exact=torch.equal(output,gold))
    ref=b.float()
    diff=(a.float()-ref).abs()
    ratio=diff/(1+ref.abs())
    bad=~(ratio<=(.008 if pr==33137 else 1e-4))
    return dict(wrong=int(bad.sum()),exact=torch.equal(a,b),raw_exact=torch.equal(output,gold),
                max_error=float(ratio.max()) if torch.isfinite(ratio).all() else None)


def args(pr,p,arm,x,z,y):
    fn,_=library(pr,"old" if arm=="aa" else arm)
    dims=[p[k] for k in ("n","m","y","z","stride","k")]
    return partial(fn,torch.cuda.current_stream().cuda_stream,x.data_ptr(),
                   z.data_ptr() if z is not None else None,y.data_ptr(),*dims)


def benchmark(run,pr,p):
    start=sync_time()
    x,z,gold=tensors(pr,p)
    saved=x.clone(),z.clone() if z is not None else None
    outputs={a:torch.empty_like(gold,memory_format=torch.contiguous_format) for a in ARMS}
    direct={a:args(pr,p,a,x,z,out) for a,out in outputs.items()}
    def poison():
        for out in outputs.values():
            out.fill_(float("nan") if out.is_floating_point() else -1)
    def verify(stage):
        controls={a:compare(pr,out,gold) for a,out in outputs.items()}
        pair=compare(pr,outputs["new"],outputs["old"])
        intact=torch.equal(x,saved[0]) and (z is None or torch.equal(z,saved[1]))
        duplicate=torch.equal(outputs["old"],outputs["aa"])
        # TOP_K returns a set. Preserve ordered equality as a separate field.
        aa_set=torch.equal(canon(pr,outputs["old"]),canon(pr,outputs["aa"]))
        ok=intact and aa_set and not pair["wrong"] and all(not d["wrong"] for d in controls.values())
        run.write("check",stage=stage,valid=ok,vsref=controls,pair=pair,duplicate=duplicate,
                  aa_set=aa_set,intact=intact,numel=gold.numel())
        return ok

    poison()
    for a in run.order(ARMS):
        direct[a]()
    if not verify("initial"):
        run.write("invalid",reason="initial")
        return False
    jobs,nodes={"direct":direct},{}
    if "graph" in phases(p):
        replay={}
        poison()
        sync_time()
        for a in run.order(ARMS):
            g=torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            direct[a]()
            g.capture_end()
            g.instantiate()
            nodes[a]=launches(g)
            g.replay()
            replay[a]=g.replay
        jobs["graph"]=replay
        if not verify("captured"):
            run.write("invalid",reason="replay")
            return False
    run.write("setup",elapsed=sync_time()-start,nodes=nodes,dtype=str(x.dtype),stride=p["stride"],
              rows=p["rows"],width=p["width"],path=p["stratum"])
    valid=True
    for phase in run.order(jobs):
        poison()
        run.bench(jobs[phase],phase,blocks=31,prep="evict")
        valid=verify(phase) and valid
    run.write("finish",elapsed=sync_time()-start,valid=valid)
    return valid


def smoke_subset(pr,cases):
    # One of each preassigned branch plus either path of segmented vs single-row CUB.
    picked={}
    for p in cases:
        name=(p["stratum"],p["m"]>1 if pr==18930 else False)
        picked.setdefault(name,p)
    return list(picked.values())


def main(a):
    if a.smoke:
        assert a.out.resolve()!=(RESULTS/"ggml").resolve()
    pr=a.pr
    assert pr!=18930, "GGML_AMENDMENT.md"
    dest=a.out/f"{pr}-{a.run}.jsonl.gz"
    seed=472366+pr*3+a.run
    with session(dest,seed,[str(HERE/n) for n in FILES]) as run:
        run.tags=dict(pr=pr,run=a.run)
        info={k:library(pr,k)[1] for k in run.order(("old","new"))}
        for key in ("commands","cccl","arch"):
            assert info["old"][key]==info["new"][key]
        run.write("change",smoke=a.smoke,build=info)
        cases=inputs(pr)
        if a.smoke:
            order=smoke_subset(pr,cases)
        else:
            order=[cases[0],*run.order(cases[1:17]),*run.order(cases[17:])]
        for p in order:
            # Same seed for both sides and both changes to the scan kernel.
            j=p["index"]
            key=pr*1000+j
            if pr in (18343,18362):
                key=p["n"]*1727+p["m"]*19+p["y"]*7+p["z"]
            torch.manual_seed((1500000000+a.run*500000000+key))
            run.tags=dict(pr=pr,run=a.run,index=j)
            success=benchmark(run,pr,p)
            print(pr,j,p["stratum"],success,flush=True)
        run.write("complete",hw=telemetry(),cases=len(order))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,required=True,choices=tuple(CASES))
    parser.add_argument("--run",type=int,required=True,choices=(0,1,2))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"ggml")
    options=parser.parse_args()
    if options.pr==18930:
        raise SystemExit("Withdrawn in GGML_AMENDMENT.md. No GPU action.")
    main(options)
