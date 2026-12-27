"""J2. Time ONNX Runtime Tile and its committed follow-up on the same input."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry

from .build import HERE,RESULTS
from .design import read
from .ggml import launches
from .ort import binary,guarded,PARAMS,launch
from .ort_build import library,digest
from .rollback_build import PR,REPAIR,MANIFEST
from .rollback_design import ARMS,PHASES,repository,seed,schedule,verify,state

FILES=("rollback.py","rollback_build.py","rollback_design.py","rollback_tests.csv","rollback_grid.csv",
       "ROLLBACK.md","ort.py","ort_build.py","ort_frame.py","ort_design.py","ort_bind.py","ort_common.cuh",
       "ort_buffers.cuh","ort_entry.cuh","ggml.py","graph_nodes.py","locked.sh")


def selected(a):
    return (PR,"old" if a=="aa" else a) if a in ("old","aa","new") else (REPAIR,a)


def binaries():
    rows=read(RESULTS/MANIFEST)
    for x in rows:
        if x["arm"]!="pre_fix":
            assert digest(library(*selected(x["arm"])).read_bytes())==x["compiled"]
        assert x["arch"]=="".join(map(str,torch.cuda.get_device_capability()))
    return rows


def bind(stack,arm,x,y,p):
    dll=binary(*selected(arm))
    fields=PARAMS()
    for i,row in enumerate([(),p["shape"],p["out"],p["extra"][0]]):
        fields[i][0]=len(row)
        for j,v in enumerate(row):
            fields[i][j+1]=v
    buffers=(ct.c_void_p*2)(x.data_ptr(),y.data_ptr())
    handle=dll.ort_setup(buffers,ct.byref(fields))
    if not handle:
        raise RuntimeError((p,arm))
    stack.callback(dll.ort_destroy,handle)
    return partial(launch,dll,handle,torch.cuda.current_stream().cuda_stream)


def source(p,device="cuda"):
    if p["src"]=="scale":
        s,r=list(repository()["new"])[p["pair"]]
        x=torch.rand(s,device=device)
        return x.repeat(tuple(n//d for n,d in zip(p["shape"],s,strict=True)))
    return torch.rand(p["shape"],device=device)


def measure(run,p,smoke,stack):
    start=sync_time()
    guards=[]
    def allocate(shape):
        return guarded(shape,torch.float32,"cuda",guards,p["offset"])
    raw=source(p)
    x=allocate(raw.shape).copy_(raw)
    gold=raw.repeat(p["extra"][0])
    assert tuple(gold.shape)==p["out"]
    fingerprint=sha256(gold.cpu().numpy().tobytes()).hexdigest() if p["src"] in ("scale","align") else ""
    ys={a:allocate(p["out"]) for a in ARMS}
    assert all(z.data_ptr()%16==p["offset"]*4 for z in (x,*ys.values()))
    funcs={a:bind(stack,a,x,out,p) for a,out in ys.items()}

    def poison():
        for z in ys.values():
            z.fill_(float("nan"))

    def check(stage):
        intact=torch.equal(raw,x)
        margin=bool((torch.cat(guards)==25).all())
        wrong={a:int(not torch.equal(y,gold)) for a,y in ys.items()}
        ok=margin and intact and not any(wrong.values())
        run.write("check",stage=stage,valid=ok,intact=intact,margin=margin,wrong=wrong)
        if not ok:
            print("Invalid",p,stage,wrong,flush=True)
        return ok

    poison()
    for a in run.order(funcs):
        funcs[a]()
    if not check("initial"):
        run.write("invalid",reason="initial")
        return False
    graphs={}
    meta={}
    poison()
    sync_time()
    for a in run.order(funcs):
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        funcs[a]()
        g.capture_end()
        g.instantiate()
        graphs[a]=g.replay
        meta[a]=launches(g)
        g.replay()
    if not check("captured"):
        run.write("invalid",reason="captured")
        return False
    run.write("setup",commands=meta,output_digest=fingerprint,elapsed=sync_time()-start)
    ok=True
    if not smoke:
        for phase in run.order(PHASES):
            poison()
            run.bench(graphs if phase=="graph" else funcs,phase,blocks=31,prep="evict")
            ok=check(phase) and ok
    run.write("finish",elapsed=sync_time()-start,valid=ok)
    return ok


@torch.inference_mode()
def main(args):
    verify()
    if args.smoke:
        assert args.out.resolve()!=(RESULTS/"rollback").resolve()
    manifest=binaries()
    r=args.run
    with session(args.out/f"tile-{r}.jsonl.gz",seed(r),[str(HERE/f) for f in FILES]) as run:
        run.write("change",builds=manifest,smoke=args.smoke,run=r)
        failures=[]
        for i,p in enumerate(schedule(r)):
            s=seed(r)+p["source_id"]
            run.tags=dict(run=r,index=p["index"],position=i)
            run.write("case",params=state(p),input_seed=s)
            print("tile",r,i,p["index"],p["src"],p["size"],flush=True)
            torch.manual_seed(s)
            with ExitStack() as stack:
                if not measure(run,p,args.smoke,stack):
                    failures.append(p["index"])
        run.tags={}
        run.write("complete",hw=telemetry(),failures=failures)
        print("invalid",failures)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"rollback")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
