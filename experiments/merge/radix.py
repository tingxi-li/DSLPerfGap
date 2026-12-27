"""Re-time CUB #12763 at reported inputs, exact functional inputs and dispatch transitions."""
from argparse import ArgumentParser
from collections import defaultdict
import ctypes as C
from functools import lru_cache,partial
from hashlib import sha256
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .cub_build import binary,digest
from .design import read
from .graph_nodes import runtime,checked
from .radix_build import PR,tag
from .radix_ci_build import exe
from .radix_design import reported,controlled,windows

FILES = ("radix.py","radix.cu","radix_build.py","radix_ci.cu","radix_ci_build.py","radix_design.py",
         "RADIX.md","radix_public.csv","radix_grid.csv","cub_build.py","graph_nodes.py","locked.sh")
PANELS = ("reported","functional","controlled")
DTYPE={8:torch.int8,16:torch.int16,32:torch.int32}
CI_SEEDS=(32719,54187,88661)


def parse_payload(b,k):
    p,observed = 0,{}
    while p<len(b):
        bits,n,a,z,d,off=struct.unpack_from("<6q",b,p)
        p+=48
        assert bits==k and 131072<=n<=262144 and d in (0,1) and off in (0,1)
        size=n*(bits//8)
        u,v=b[p:p+size],b[p+size:p+2*size]
        assert len(u)==len(v)==size
        p+=2*size
        key=(a,z,bool(d))
        assert key not in observed
        desc=dict(k=k,v=0,o=64,n=n,first=a,last=z,descending=bool(d),offset=off,
                  entropy="C2H",input_hash=sha256(u).hexdigest(),output_hash=sha256(v).hexdigest())
        observed[key]=(desc,u,v)
    assert set(observed)==set(windows(k)),list(observed)
    return observed


def capture_cases(arm,k,seed):
    start=perf_counter()
    program=exe(arm,k)
    with TemporaryDirectory() as temp:
        env=dict(os.environ)
        env.pop("C2H_SEED_COUNT_OVERRIDE",None)
        proc=subprocess.run([program,"--rng-seed",str(seed),"--order","decl","--colour-mode","none"],
                            cwd=temp,env=env,text=True,capture_output=True)
        print(arm,k,proc.returncode,proc.stdout[-420:],proc.stderr[-420:],flush=True)
        proc.check_returncode()
        counts=re.search(r"All tests passed\s*\((\d+) assertions? in (\d+) test cases?\)",proc.stdout)
        if counts is None:
            raise ValueError(proc.stdout[-400:])
        raw=Path(temp,"capture.bin").read_bytes()
    cases=parse_payload(raw,k)
    return cases,dict(version=arm,k=k,rng=seed,assertions=int(counts[1]),tests=int(counts[2]),
                      payload=sha256(raw).hexdigest(),binary=digest(program),elapsed=perf_counter()-start)


def upstream(trial):
    records,pool=[],{}
    for k in (8,16):
        for arm in (("old","new") if trial!=1 else ("new","old")):
            cases,summary=capture_cases(arm,k,CI_SEEDS[trial])
            if k in pool:
                assert pool[k]==cases
                assert records[-1]["payload"]==summary["payload"]
            pool[k]=cases
            records.append(summary)
    return records,pool


def expected_numpy(x,bits,a,z,descending):
    """Order by the requested bits after biasing signed keys."""
    assert x.ndim==1 and x.dtype==np.dtype("int"+str(bits))
    assert 0<=a<=z<=bits<=32
    signed=x.astype(np.int64)+(1<<(bits-1))
    digit=(signed>>a)&((1<<(z-a))-1)
    ix=np.argsort(-digit if descending else digit,kind="stable")
    return x[ix],ix


def reference(x,values,bits,a,z,descending):
    if x.numel()<=2**20:
        keys,idx=expected_numpy(x.cpu().numpy(),bits,a,z,descending)
        ref=torch.from_numpy(keys).cuda()
        ix=torch.from_numpy(idx).cuda() if values is not None else None
    elif a==0 and z==bits:
        ref,ix=torch.sort(x,stable=True,descending=descending)
    else:
        scores=x.to(torch.int64)
        scores.add_(1<<(bits-1)).bitwise_right_shift_(a).bitwise_and_((1<<(z-a))-1)
        _,ix=torch.sort(scores,stable=True,descending=descending)
        ref=x.index_select(0,ix)
    if values is None:
        return ref,None
    # Limit the index span of the output buffer for 128-bit values.
    reordered=torch.empty_like(values)
    cap=1<<23
    for start in range(0,len(ix),cap):
        end=start+cap
        torch.index_select(values,0,ix[start:end],out=reordered[start:end])
    return ref,reordered


def tensors(info,captured=None):
    k,n,v=info["k"],info["n"],info["v"]
    if captured:
        x=torch.frombuffer(bytearray(captured[1]),dtype=DTYPE[k]).cuda()
        assert x.numel()==n
        return x,None
    def draw():
        return torch.randint(-(1<<(k-1)),1<<(k-1),(n,),device="cuda",dtype=DTYPE[k])
    x=draw()
    for _ in range({"1":0,"0.544":2,"0.201":4}[info["entropy"]]):
        x.bitwise_and_(draw())
    y=torch.randint(-128,128,(n,v//8),device="cuda",dtype=torch.int8) if v else None
    return x,y


class Params(C.Structure):
    _fields_=[("func",C.c_void_p),("grid",C.c_uint*3),("block",C.c_uint*3),("shared",C.c_uint),
              ("args",C.c_void_p),("extra",C.c_void_p)]


def inspect_graph(g):
    cd=runtime()
    cd.cudaGraphKernelNodeGetParams.argtypes=[C.c_void_p,C.POINTER(Params)]
    cd.cudaFuncGetName.argtypes=[C.POINTER(C.c_char_p),C.c_void_p]
    cd.cudaGetLastError.argtypes=[]
    handle=g.raw_cuda_graph()
    n=C.c_size_t()
    checked(cd.cudaGraphGetNodes(handle,None,C.byref(n)))
    nodes=(C.c_void_p*n.value)()
    checked(cd.cudaGraphGetNodes(handle,nodes,C.byref(n)))
    detail=[]
    for node in nodes:
        kind=C.c_int()
        checked(cd.cudaGraphNodeGetType(node,C.byref(kind)))
        r=dict(kind=kind.value)
        if kind.value==0:
            p=Params()
            checked(cd.cudaGraphKernelNodeGetParams(node,C.byref(p)))
            name=C.c_char_p()
            rc=cd.cudaFuncGetName(C.byref(name),p.func)
            if rc:
                cd.cudaGetLastError()
            m=re.search(rb"RadixSort(\w+?)Kernel",name.value or b"")
            r.update(grid=list(p.grid),block=list(p.block),smem=p.shared,
                     kernel=m.group(1).decode() if m else "other",status=rc)
        detail.append(r)
    return detail


@lru_cache(maxsize=None)
def wrapper(commit,k,o,test):
    lib=binary(commit,"ci_"+str(k) if test else tag(k,o))
    f=C.CDLL(str(lib),mode=C.RTLD_LOCAL)
    ptr=C.c_void_p
    base=[ptr,C.POINTER(C.c_size_t),ptr,ptr]
    if test:
        fn=f.launch_test
        types=[C.c_bool,*base,C.c_size_t]
        source="radix_ci_builds.csv"
    else:
        fn=f.launch_radix
        types=[C.c_int,*base,ptr,ptr,C.c_int64]
        source="radix_builds.csv"
    entries=[r for r in read(RESULTS/source) if r["commit"]==commit and r["binary"]==lib.stem]
    assert entries and {r["digest"] for r in entries}=={digest(lib)}
    fn.restype=C.c_int
    fn.argtypes=types+[C.c_int,C.c_int,ptr]
    return fn


def target(x,values,out,packed,info,arm,test,full):
    fn=wrapper(PR[arm],info["k"],info["o"],test)
    args=[x.data_ptr(),out.data_ptr()]
    if not test:
        assert not info["descending"]
        args.extend([None,None] if values is None else [values.data_ptr(),packed.data_ptr()])
    args.extend([info["n"],0 if full else info["first"], info["k"] if full else info["last"],
                 torch.cuda.current_stream().cuda_stream])
    which=info["descending"] if test else info["v"]
    required=C.c_size_t(0)
    checked(fn(which,None,C.byref(required),*args))
    assert required.value>0

    def launch(storage):
        n=C.c_size_t(required.value)
        checked(fn(which,storage,C.byref(n),*args))
    return launch,required.value


def agrees(out,ref):
    return all(a is b if b is None else torch.equal(a,b) for a,b in zip(out,ref,strict=True))


def benchmark(run,info,x,values,captured):
    panel=run.tags["panel"]
    test=panel=="functional"
    revisions=("old","new") if panel=="reported" else tuple(PR)
    start=sync_time()
    saved=(x.clone(),None if values is None else values.clone())
    gold={False:reference(x,values,info["k"],info["first"],info["last"],info["descending"])}
    if test:
        assert gold[False][0].cpu().numpy().tobytes()==captured[2]
        gold[True]=reference(x,values,info["k"],0,info["k"],info["descending"])
    outputs,builders,needed={}, {}, {}
    for arm in revisions:
        for full in gold:
            name=arm+("_full" if full else "")
            y=(torch.empty_like(x),torch.empty_like(values) if values is not None else None)
            outputs[name]=y
            builders[name],needed[name]=target(x,values,*y,info,arm,test,full)
    offset=info["offset"]
    store=torch.empty(max(needed.values())+offset,device="cuda",dtype=torch.uint8)
    direct={k:partial(fn,store.data_ptr()+offset) for k,fn in builders.items()}
    direct["aa"]=direct["old"]
    jobs,meta={"direct":direct},{}

    def check(phase):
        ok={k:agrees(y,gold[k.endswith("_full")]) for k,y in outputs.items()}
        intact=agrees((x,values),saved)
        run.write("check",phase=phase,correct=ok,intact=intact,valid=all(ok.values()) and intact)
        return all(ok.values()) and intact

    for name in run.order(direct):
        direct[name]()
    if not check("initial"):
        run.write("invalid",failure="initial")
        return False
    if panel!="reported":
        replays={}
        sync_time()
        for name in run.order(direct):
            graph=torch.cuda.CUDAGraph(keep_graph=True)
            graph.capture_begin()
            direct[name]()
            graph.capture_end()
            graph.instantiate()
            meta[name]=inspect_graph(graph)
            assert meta[name]
            replays[name]=graph.replay
            graph.replay()
        jobs["graph"]=replays
        if not check("captured"):
            run.write("invalid",failure="capture")
            return False
    run.write("setup",required=needed,nodes=meta,elapsed=sync_time()-start)
    success=True
    for phase in run.order(jobs):
        run.bench(jobs[phase],phase,prep="evict",blocks=31)
        success=check(phase) and success
    if not success:
        run.write("invalid",failure="after")
    return success


def inputs(panel,pool):
    if panel=="functional":
        return [[(i*18+j,*unpack(pool[k][key]))] for i,k in enumerate((8,16)) for j,key in enumerate(windows(k))]
    if panel=="reported":
        return [[(j,c,None)] for j,c in enumerate(reported())]
    groups=defaultdict(list)
    for j,c in enumerate(controlled()):
        groups[c["n"],c["k"],c["v"]].append((j,c,None))
    return list(groups.values())


def unpack(example):
    return example[0],example


def small(panel,groups):
    if panel=="functional":
        return [groups[j] for j in (0,2,7,20,34)]
    if panel=="reported":
        return [groups[j] for j in (0,2,60,190)]+[next(g for g in groups if
                g[0][1]["k"]==16 and g[0][1]["n"]==2**28 and g[0][1]["v"]==128)]
    return [g[:1]+g[-1:] for g in groups if (g[0][1]["k"],g[0][1]["n"],g[0][1]["v"]) in
            ((8,4864,0),(16,4865,32),(16,2**24,32),(32,65536,0))]


@torch.inference_mode()
def main(args):
    test=args.panel=="functional"
    upstream_runs,pool=upstream(args.run) if test else ([],{})
    seed=730657+10000*args.run+PANELS.index(args.panel)
    path=args.out/f"{args.panel}-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/n) for n in FILES]) as run:
        run.tags=dict(panel=args.panel,run=args.run)
        run.write("change",smoke=args.smoke,revisions=PR,cases=upstream_runs,
                  builds={f:digest(RESULTS/f) for f in ("radix_ci_builds.csv","radix_builds.csv")})
        cases=inputs(args.panel,pool)
        if args.smoke:
            cases=small(args.panel,cases)
        for g in run.order(cases):
            ident=g[0][0]
            torch.manual_seed(seed+ident)
            x,v=tensors(g[0][1],g[0][2])
            for j,c,actual in run.order(g):
                run.tags=dict(panel=args.panel,run=args.run,index=j,group=ident,**c)
                ok=benchmark(run,c,x,v,actual)
                print(args.panel,j,c["k"],c["v"],c["n"],c["first"],c["last"],ok,flush=True)
            del x,v
            if g[0][1]["n"]>=2**24:
                torch.cuda.empty_cache()
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--panel",choices=PANELS,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"radix")
    main(p.parse_args())
