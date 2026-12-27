"""A100 inference-only replays of both sides of the two TopK changes."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry

from .bounds_build import validate
from .bounds_call import Pair,make,reference,assess
from .bounds_design import ARMS,PARTS,PREP,check,data_seed,seed,schedule
from .bounds_nodes import machine,stats
from .build import HERE,RESULTS
from .design import read
from .driver_graph import launches
from .lm_inputs import signature

ROOT=RESULTS/"bounds"
FILES=("BOUNDS.md","bounds_sources.csv","bounds_grid.csv","bounds_evidence.csv","bounds_source.py",
       "bounds_build.py","bounds_host.cuh","bounds_design.py","bounds_nodes.py","bounds_call.py",
       "bounds.py","driver_graph.py","graph_nodes.py","lm_inputs.py","locked.sh")


def ensure(run,c,objects,ref,x,stage,functions):
    details={}
    for tag,op in objects.items():
        if functions is not None:
            op.poison()
            functions[tag]()
        details[tag]=assess(x,op,ref,c["ordered"])
    same=all(torch.equal(objects[t].a,objects[u].a) and torch.equal(objects[t].y,objects[u].y)
             for t,u in (("old","aa"),("reverted","duplicate")))
    errors=[t for t,d in details.items() if not d["ok"]]
    agree={t:torch.equal(objects["old"].a,v.a) for t,v in objects.items()}
    run.write("check",stage=stage,details=details,same=same,equal_indices=agree,errors=errors)
    assert same and not errors,(same,errors)


def capture(op):
    op()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    op()
    g.capture_end()
    g.instantiate()
    return g.replay,launches(g)


def single(run,c,r,smoke,lookup):
    start=sync_time()
    x=make(c,data_seed(c,r))
    initial=signature([x.view(-1)])
    ref,ties,repeated=reference(x,c)
    run.write("case",params=c,data_seed=data_seed(c,r),flat=initial,ref=signature([ref]),ties=ties,repeated=repeated)
    objects={a:Pair(x,c,a) for a in run.order(ARMS)}
    ensure(run,c,objects,ref,x,"direct",objects)
    traces={}
    functions={}
    for a in run.order(ARMS):
        functions[a],traces[a]=capture(objects[a])
    description=stats(c,traces,lookup)
    ensure(run,c,objects,ref,x,"graph",functions)
    run.write("setup",elapsed=sync_time()-start,nodes=traces,description=description)
    if not smoke:
        for phase in run.order(PREP):
            run.bench(functions,phase,blocks=31,prep=PREP[phase])
            ensure(run,c,objects,ref,x,phase,None)
    final=signature([x.view(-1)])
    assert final==initial
    run.write("finish",flat=final,seconds=sync_time()-start)


@torch.inference_mode()
def main(part,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    check()
    libs=validate(local=True)
    records=read(RESULTS/"bounds_machine.csv")
    lut=machine(records)
    with session(folder/f"{part}-{r}.jsonl.gz",seed(part,r),[str(HERE/v) for v in FILES]) as run:
        jobs=schedule(part,r)
        run.write("panel",part=part,run=r,smoke=smoke,library=libs,machine=records)
        for pos,c in enumerate(jobs):
            print(part,r,pos,c["index"],c["shape"],c["k"],flush=True)
            run.tags=dict(run=r,part=part,index=c["index"],pos=pos)
            single(run,c,r,smoke,lut)
        run.tags={}
        run.write("complete",count=len(jobs),hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--part",choices=PARTS,required=True)
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.part,a.run,a.smoke,a.out)
