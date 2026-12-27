"""Compare WarpReduce and WarpReduceBatched at fixed data and output size."""
from argparse import ArgumentParser
import ctypes as C
from functools import lru_cache,partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments.pilot.common import session, sync_time, telemetry
from .build import HERE, RESULTS
from .cub_build import binary,digest
from .graph_nodes import checked
from .warp_build import HISTORY, TYPES, ROWS, cases, variants, read, tag

FILES = ("WARP.md","warp.py","warp.cu","warp_build.py","warp_history.csv",
         "cub_build.py","graph_nodes.py","locked.sh")
DTYPE = dict(sum=torch.int64,xor=torch.int64,imin=torch.int64,
             f32=torch.float32,f16=torch.float16,bf16=torch.bfloat16,f64=torch.float64)


def inputs(op,seed):
    rng = np.random.default_rng(seed)
    shape = (ROWS,32)
    if op=="xor":
        x = rng.bit_generator.random_raw(shape).view(np.int64)
    else:
        a = 2**50 if op in ("sum","imin") else 233
        x = rng.integers(-a,a,size=shape,dtype=np.int64)
    return x


def expected(op,x,n):
    return {"sum":np.add,"xor":np.bitwise_xor}.get(op,np.minimum).reduce(x[:,:n],axis=1)


@lru_cache(maxsize=1)
def manifest():
    return {(r["commit"],r["binary"]):r["digest"] for r in read(RESULTS/"warp_builds.csv")}


@lru_cache(maxsize=None)
def entry(commit,which,op):
    name = tag(which,op)
    file = binary(commit,name)
    assert digest(file)==manifest()[commit,name]
    f = C.CDLL(str(file),mode=C.RTLD_LOCAL).launch_warp
    f.argtypes = [C.c_void_p,C.c_void_p]+[C.c_int]*4+[C.c_void_p]
    f.restype = C.c_int
    return f


def launch(fn,*args):
    checked(fn(*args))


def bench(run,x,saved,reference,c):
    start = sync_time()
    y,jobs,replay = {},{},{}
    for p,op,arm,mode,commit in variants():
        if run.tags["pr"]!=p or op!=c["op"] or (c["b"]<=0 and mode!="raw"):
            continue
        f = entry(commit,mode,op)
        y[arm] = torch.empty_like(reference)
        jobs[arm] = partial(launch,f,x.data_ptr(),y[arm].data_ptr(),ROWS,c["b"],c["nvalid"],
                            c["rounds"],torch.cuda.current_stream().cuda_stream)
    jobs["aa"] = jobs["old"]

    def correct(stage):
        status = {k:torch.equal(t,reference) for k,t in y.items()}
        intact = torch.equal(x,saved)
        ok = intact and all(status.values())
        run.write("check",stage=stage,correct=status,intact=intact,ok=ok)
        return ok

    # Force any output that was not written to fail the reference check.
    for v in y.values():
        v.copy_(torch.bitwise_not(reference) if not reference.is_floating_point() else torch.full_like(v,torch.nan))
    for name in run.order(jobs):
        jobs[name]()
    if not correct("initial"):
        run.write("invalid",failure="initial")
        return False
    sync_time()
    for name in run.order(jobs):
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        jobs[name]()
        graph.capture_end()
        replay[name] = graph.replay
        graph.replay()
    if not correct("graph"):
        run.write("invalid",failure="graph")
        return False
    run.write("setup",elapsed=sync_time()-start)
    run.bench(replay,"graph",blocks=31,prep="evict")
    if not correct("timed"):
        run.write("invalid",failure="timed")
        return False
    return True


@torch.inference_mode()
def main(args):
    seed = 351377+args.run*100000+args.pr
    path = args.out/f"{args.pr}-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        p = args.pr
        plan = list(enumerate(cases(p)))
        if args.smoke:
            plan = [(j,c) for j,c in plan if (c["b"],c["nvalid"],c["rounds"]) in
                    ((-2,17,128),(-1,17,128),(0,32,128),(3,32,1),(8,32,128),(9,32,128))]
        run.tags = dict(pr=p,run=args.run)
        run.write("change",smoke=args.smoke,revisions=HISTORY[p],builds=digest(RESULTS/"warp_builds.csv"))
        cache = {}
        for idx,op in enumerate(TYPES[p]):
            cpu = inputs(op,seed+idx)
            def place(a):
                return torch.from_numpy(a).to(device="cuda",dtype=DTYPE[op])
            x = place(cpu)
            refs = {n:place(expected(op,cpu,n)) for n in {c["nvalid"] for _,c in plan}}
            cache[op] = x,x.clone(),refs,sha256(cpu.tobytes()).hexdigest()
        for j,c in run.order(plan):
            x,saved,refs,stamp = cache[c["op"]]
            run.tags = dict(pr=p,run=args.run,index=j,input_hash=stamp,**c)
            ok = bench(run,x,saved,refs[c["nvalid"]],c)
            print(p,j,c,ok,flush=True)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pr",type=int,choices=TYPES,required=True)
    parser.add_argument("--run",type=int,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"warp")
    main(parser.parse_args())
