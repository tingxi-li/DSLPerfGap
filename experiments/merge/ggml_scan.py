"""Cumsum numerical and path intervention, after inspecting PRs 18448 and 33576."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import ctypes as ct

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .design import read
from .ggml import FILES,library,launches,tensors,compare
from .ggml_build import digest
from .ggml_design import inputs
from .ggml_scan_build import target

EXTRA=("ggml_scan.py","ggml_scan_build.py")
BASE={"pre":(18343,"old"),"old":(18362,"old"),"aa":(18362,"old"),"new":(18362,"new")}


def load():
    arms={k:library(*v)[0] for k,v in BASE.items()}
    recorded=read(RESULTS/"ggml_scan_build.csv")
    for row in recorded:
        path=target(row["arm"])/"scan.so"
        assert digest(path.read_bytes())==row["library"]
        fn=ct.CDLL(str(path),mode=ct.RTLD_LOCAL).merge_ggml_call
        fn.argtypes=arms["old"].argtypes
        fn.restype=None
        arms[row["arm"]]=fn
    return arms,recorded


def benchmark(run,arms,config,r,smoke):
    dims=[config[k] for k in ("n","m","y","z","stride","k")]
    n,m,y,z,*_=dims
    run.tags=dict(index=config["index"],run=r,n=n,m=m,y=y,z=z)
    torch.manual_seed(1500000000+r*500000000+n*1727+m*19+y*7+z)
    x,_,ref=tensors(18362,config)
    saved=x.clone()
    out={a:torch.empty_like(ref) for a in arms}
    funcs={a:partial(fn,torch.cuda.current_stream().cuda_stream,x.data_ptr(),None,out[a].data_ptr(),*dims)
           for a,fn in arms.items()}
    graphs={}
    meta={}
    for a in run.order(funcs):
        funcs[a]()
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        funcs[a]()
        g.capture_end()
        g.instantiate()
        meta[a]=launches(g)
        graphs[a]=g.replay
    run.write("nodes",meta=meta)

    valid=set(arms)

    def check(j,stage):
        per={a:compare(18362,data,ref) for a,data in out.items()}
        pairs={a:compare(18362,data,out["old"]) for a,data in out.items()}
        intact=torch.equal(x,saved)
        passed=[a for a in arms if not per[a]["wrong"] and not pairs[a]["wrong"] and intact]
        valid.intersection_update(passed)
        run.write("check",stage=stage,draw=j,vsref=per,pair=pairs,passed=passed,
                  intact=intact,valid=len(passed)==len(arms))

    for i in range(2 if smoke else 10):
        if i:
            x.uniform_()
            saved.copy_(x)
            ref.copy_(x.double().cumsum(1))
        for phase in run.order(("graph","direct")):
            f=graphs if phase=="graph" else funcs
            for a in run.order(f):
                out[a].fill_(float("nan"))
                f[a]()
            check(i,phase)
    # Do not use either version with the upstream synchronization concern for
    # inference. Keep its diagnostic numerical results, with no timing here.
    selected=valid-{"late","new"}
    if {"old","aa"}<=selected:
        timed={a:graphs[a] for a in sorted(selected)}
        run.bench(timed,"diagnostic",prep="evict",blocks=31)
        # Recheck all, overwriting untouched buffers to avoid stale output.
        for a in run.order(graphs):
            if a not in selected:
                out[a].fill_(float("nan"))
                graphs[a]()
        check(-1,"after")
    run.write("finish",accepted=sorted(valid),considered=sorted(selected),hw=telemetry())
    return sorted(valid)


def main(a):
    if a.smoke:
        assert a.out.resolve()!=(RESULTS/"ggml_scan").resolve()
    path=a.out/f"scan-{a.run}.jsonl.gz"
    with session(path,1947110+a.run,[str(HERE/x) for x in (*FILES,*EXTRA)]) as run:
        arms,build=load()
        run.write("change",run=a.run,build=build,smoke=a.smoke)
        tests=inputs(18362)
        if a.smoke:
            tests=[tests[0],tests[5],tests[-1]]
        for p in run.order(tests):
            ok=benchmark(run,arms,p,a.run,a.smoke)
            print(p["index"],p["n"],p["rows"],ok,flush=True)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULTS/"ggml_scan")
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
