"""L. Direct and graph time on a single shared, guarded output buffer."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .aten_build import TIP
from .build import HERE,RESULTS
from .design import read
from .driver_graph import launches
from .lanes_build import MANIFEST,binary
from .lanes_design import ARMS,PHASES,draw,seed,sequence,verify
from .lanes_extract import SELECT,exported
from .lanes_frame import digest,revisions
from .lanes_inputs import TAG,equal,make_inputs

FILES=("lanes.py","lanes_inputs.py","lanes_extract.py","lanes_frame.py","lanes_build.py",
       "lanes_evidence.py","lanes_design.py","lanes_examples.csv","lanes_grid.csv",
       "lanes_revisions.csv","LANES.md","LANES_EXEC.md","aten_frame.py","aten_build.py",
       "driver_graph.py","design.py")


def load(pr):
    assert torch.version.git_version==TIP
    arch="".join(map(str,torch.cuda.get_device_capability()))
    rows=[x for x in read(RESULTS/MANIFEST) if int(x["pr"])==pr]
    assert [x["side"] for x in rows]==["old","new"]
    ops={}
    for z in rows:
        side=z["side"]
        path=binary(pr,side)
        assert z["revision"]==revisions()[pr][side] and z["api"]==TIP and z["arch"]==arch
        assert digest(path.read_bytes())==z["compiled"] and z["symbol"]==exported(pr,side)
        torch.ops.load_library(path)
        ops[side]=getattr(torch.ops,z["symbol"]).run
    return rows,ops


class Restore:
    """Hook the 256 MiB sweep and restore each input *before* the sweep."""
    def __init__(self,buffer,reset):
        self.buffer=buffer
        self.reset=reset

    def fill_(self,value):
        self.reset()
        self.buffer.fill_(value)


def case(run,q,r,ops,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    args,ref,guards,meta=make_inputs(q,r)
    y,x,aux,params=args
    inplace=q["op"]=="triangle" and bool(params[2])
    reset=partial(y.copy_,x) if inplace else partial(y.fill_,float("nan") if y.is_floating_point() else -127)
    pristine=(x.clone(),aux.clone())
    run.write("case",params=q,draw=draw(q,r),layout=[t.data_ptr()%16 for t in (x,aux,y)],
              inplace=inplace,shape=list(y.shape),dtype=str(y.dtype),args=params,meta=meta)
    calls={a:partial(ops["old" if a=="aa" else a],*args) for a in ARMS}

    def check(funcs,stage):
        tests={}
        for name in run.order(ARMS):
            reset()
            funcs[name]()
            tests[name]=equal(y,ref)
        good=all(equal(v,z) for v,z in zip((x,aux),pristine,strict=True))
        untouched=all(bool(torch.all(g==TAG)) for g in guards)
        passed=all(tests.values()) and good and untouched
        run.write("check",stage=stage,exact=tests,valid=passed,intact=good,guards=untouched)
        return passed

    def warm(funcs):
        for _ in range(3):
            for a in run.order(ARMS):
                reset()
                funcs[a]()
        sync_time()

    ok=check(calls,"initial")
    if ok:
        warm(calls)
        graphs,nodes={},{}
        for a in run.order(ARMS):
            graph=torch.cuda.CUDAGraph(keep_graph=True)
            graph.capture_begin()
            calls[a]()
            graph.capture_end()
            graph.instantiate()
            nodes[a]=launches(graph)
            graphs[a]=graph.replay
        assert nodes["old"]==nodes["aa"]
        modes=run.order(PHASES)
        run.write("setup",nodes=nodes,modes=modes)
        ok=check(graphs,"capture")
        for phase in modes:
            if not ok:
                break
            funcs=graphs if phase=="graph" else calls
            if not smoke:
                warm(funcs)
                buffer=run.scratch
                run.scratch=Restore(buffer,reset)
                try:
                    run.bench(funcs,phase,blocks=31,warm=0,prep="evict",restore=True)
                finally:
                    run.scratch=buffer
            ok=check(funcs,phase)
    run.write("finish",valid=ok,elapsed=sync_time()-start,hw=telemetry())
    return ok


@torch.no_grad()
def main(args):
    p,r=args.pr,args.run
    verify()
    builds,ops=load(p)
    with session(args.out/f"{p}-{r}.jsonl.gz",seed(p,r),[HERE/f for f in FILES]) as run:
        rows=sequence(p,r)
        run.write("configuration",pr=p,run=r,smoke=args.smoke,builds=builds,
                  shared=torch.cuda.get_device_properties(0).shared_memory_per_block)
        failures=[]
        for pos,q in enumerate(rows):
            run.tags=dict(pr=p,index=q["index"],run=r,position=pos)
            if not case(run,q,r,ops,args.smoke):
                failures.append(q["index"])
            if pos%10==0:
                print(p,r,pos+1,len(rows),failures,flush=True)
        run.tags={}
        run.write("complete",n=len(rows),failures=failures)
        print("Complete",p,r,len(rows),failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,required=True,choices=SELECT)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"lanes")
    main(parser.parse_args())
