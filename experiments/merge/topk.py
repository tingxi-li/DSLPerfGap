"""Matched TOP_K at the entry point and in the project's own test-backend-ops."""
from argparse import ArgumentParser
import ctypes as ct
from functools import partial
import os
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .design import read
from .ggml import compare,launches,tensors
from .topk_build import BASE,PR,binary,digest
from .topk_wide import MANIFEST,ARMS,wrapper
from .topk_design import grid,arms,CONFIG,SETTINGS,sequence,SELECT,ANCHOR

FILES=("TOPK.md","topk.py","topk_build.py","topk_design.py","topk_wide.py","topk_grid.csv","ggml.py",
       "ggml_build.py","ggml_frame.py","ggml_revisions.csv","ggml_design.py","ggml_call.cu",
       "graph_nodes.py","locked.sh")


def binaries():
    table={row["arm"]:row for row in read(RESULTS/MANIFEST)}
    assert set(table)==set(ARMS)
    for arm,record in table.items():
        side=ARMS[arm][0]
        assert record["revision"]==BASE[side] and record["graphs"]=="1"
        assert record["wrapper"]==digest(wrapper(arm).read_bytes())
        if arm==side:
            for cap,col in ((False,"stock"),(True,"cap")):
                assert record[col]==digest(binary(side,cap).read_bytes())
    return table


def native(run,mode,attempt,smoke):
    cap,disable=CONFIG[mode]
    test=mode=="test"
    env=dict(os.environ)
    env.pop("GGML_CUDA_DISABLE_GRAPHS",None)
    if disable:
        env["GGML_CUDA_DISABLE_GRAPHS"]="1"
    for side in sequence(mode,attempt):
        cmd=["test" if test else "perf","-b","CUDA0","-o","TOP_K","--output","sql"]
        if test:
            if smoke:
                cmd+=["-p",r"ne=\[1025,2,1,3\],k=7,"]
        else:
            cmd+=["-p",ANCHOR if smoke else SELECT]
        print("start",mode,attempt,side,cmd,flush=True)
        start=perf_counter()
        p=subprocess.run([binary(side,cap),*cmd],capture_output=True,text=True,env=env)
        n=p.stdout.count("INSERT INTO test_backend_ops")
        print("finished",p.returncode,side,n,round(perf_counter()-start,3),p.stderr[-146:],flush=True)
        run.write("project",mode=mode,side=side,cap=cap,disable=disable,args=cmd,returncode=p.returncode,
                  stdout=p.stdout,stderr=p.stderr,elapsed=perf_counter()-start,hw=telemetry())
        if p.returncode<0:
            raise RuntimeError((side,p.returncode))
        if not smoke:
            assert n>0


def handlers():
    table={}
    for a in ARMS:
        fn=ct.CDLL(str(wrapper(a)),mode=ct.RTLD_LOCAL).merge_ggml_call
        fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*6
        fn.restype=None
        table[a]=fn
    return dict(table,aa=table["old"])


def prefix(run,spec):
    # All rows contain a permutation of 0..4094 and zero, one or two smaller keys.
    n,m,k=spec["n"],spec["m"],spec["k"]
    order=torch.rand((m,4095),device="cuda").argsort(dim=1)
    values=torch.arange(4095,device="cuda",dtype=torch.float32)
    common=torch.empty((m,4095),device="cuda").scatter_(1,order,values.expand(m,-1))
    extra=-torch.arange(1,n-4095+1,dtype=torch.float32,device="cuda")
    x=torch.cat((common,extra.expand(m,-1)),dim=1).contiguous()
    gold=order[:,-k:].to(torch.int32)
    run.write("prefix",control=spec["control"],prefix=digest(x[:,:4095].cpu().numpy().tobytes()),
              input=digest(x.cpu().numpy().tobytes()),gold=digest(gold.cpu().numpy().tobytes()))
    return x,None,gold


def measure(run,spec,table):
    start=sync_time()
    x,_,gold=prefix(run,spec) if spec["control"] else tensors(PR,spec)
    saved=x.clone()
    y={name:torch.empty_like(gold,memory_format=torch.contiguous_format) for name in arms(spec)}
    dims=[spec[k] for k in ("n","m","y","z","stride","k")]
    direct={a:partial(table[a],torch.cuda.current_stream().cuda_stream,x.data_ptr(),None,out.data_ptr(),*dims)
            for a,out in y.items()}

    def poison():
        for out in y.values():
            out.fill_(-1)

    def check(stage):
        intact=torch.equal(x,saved)
        outcomes={a:compare(PR,out,gold) for a,out in y.items()}
        comparisons={a:compare(PR,out,y["old"]) for a,out in y.items() if a!="old"}
        ok=intact and all(not q["wrong"] for group in (outcomes,comparisons) for q in group.values())
        run.write("check",stage=stage,valid=ok,intact=intact,oracle=outcomes,controls=comparisons)
        return ok

    poison()
    for a in run.order(direct):
        direct[a]()
    if not check("initial"):
        run.write("invalid",reason="initial")
        return False
    replays,meta={},{}
    poison()
    sync_time()
    for a in run.order(direct):
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        direct[a]()
        g.capture_end()
        g.instantiate()
        meta[a]=launches(g)
        replays[a]=g.replay
        g.replay()
    if not check("captured"):
        run.write("invalid",reason="capture")
        return False
    run.write("setup",nodes=meta,elapsed=sync_time()-start)
    ok=True
    jobs={"direct":direct,"graph":replays}
    for phase in run.order(jobs):
        poison()
        run.bench(jobs[phase],phase,prep="evict",blocks=31)
        ok=check(phase) and ok
    run.write("finish",valid=ok,elapsed=sync_time()-start)
    return ok


@torch.inference_mode()
def main(args):
    if args.smoke:
        assert args.out.resolve()!=(RESULTS/"topk").resolve()
    trial,panel=args.run,args.panel
    path=args.out/f"{panel}-{trial}.jsonl.gz"
    builds=binaries()
    with session(path,7883071+trial,[str(HERE/name) for name in FILES]) as run:
        run.tags=dict(panel=panel,run=trial)
        run.write("change",smoke=args.smoke,builds=builds)
        if panel=="launcher":
            table=handlers()
            for p in run.order(list(grid())):
                if args.smoke and (p["n"],p["m"],p["k"]) not in {
                    (151936,1,40),(513,109,8),(1025,2,8),(2048,128,16),(4096,109,16),(4097,1,16)}:
                    continue
                i=p["index"]
                run.tags=dict(panel=panel,run=trial,index=i)
                key=500+int(p["control"]) if p["control"] else i
                torch.manual_seed(1500000000+trial*500000000+PR*1000+key)
                success=measure(run,p,table)
                print(panel,trial,i,p["n"],p["m"],p["k"],success,flush=True)
                if args.smoke and not success:
                    raise ValueError(p)
        elif panel=="test":
            assert trial==0
            native(run,panel,trial,args.smoke)
        else:
            for mode in SETTINGS[trial:]+SETTINGS[:trial]:
                native(run,mode,trial,args.smoke)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--panel",choices=("launcher","test","perf"),required=True)
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"topk")
    main(p.parse_args())
