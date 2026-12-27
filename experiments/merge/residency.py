"""Controlled dynamic reservations on unaltered TopK machine code."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .bounds_build import validate as libraries
from .bounds_call import Pair,assess,make,reference
from .bounds_nodes import machine
from .build import HERE,RESULTS
from .design import read
from .driver_graph import launches
from .lm_inputs import signature
from .residency_design import ARMS,GROUPS,PREP,ROWS,check,schedule,seed
from .residency_driver import cutoff,edit,function,gpu,read_node,selection
from .residency_nodes import check_device,validate

ROOT=RESULTS/"residency"
FILES=("RESIDENCY.md","residency_grid.csv","residency_design.py","residency_driver.py",
       "residency_nodes.py","residency.py","bounds_protocol.sha256","bounds_call.py","bounds_build.py",
       "bounds_design.py","bounds_nodes.py","driver_graph.py","lm_inputs.py","locked.sh")


def capture(op):
    op()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    op()
    g.capture_end()
    return g


def commission(x,c):
    guard=Pair(x,c,"cap")
    g=capture(guard)
    p=read_node(selection(g))
    assert p.block[0]==512
    limit=cutoff(function(p))
    meta=edit(g,limit)
    g.instantiate()
    g.replay()
    sync_time()
    assert guard.safe()
    return limit,meta


def measure(run,c,x,d,lookup,smoke):
    start=sync_time()
    op={a:Pair(x,c,ARMS[a][0]) for a in run.order(ARMS)}
    ref,ties,dups=reference(x,c)
    first=signature([x])
    run.write("case",params=c,flat=first,ref=signature([ref]),ties=ties,dups=dups)
    graphs,records,traces={},{},{}
    for a in run.order(ARMS):
        g=capture(op[a])
        offset=ARMS[a][1]
        records[a]=edit(g,0 if offset is None else d+offset)
        g.instantiate()
        graphs[a]=g.replay
        traces[a]=launches(g)
    validate(c,records,traces,d,lookup)
    run.write("setup",description=records,nodes=traces,elapsed=sync_time()-start)

    def verify(phase):
        details={a:assess(x,pair,ref,c["ordered"]) for a,pair in op.items()}
        # All reservations on an otherwise identical binary and launch must yield identical pairs.
        equal={a:torch.equal(op[ARMS[a][0]].a,pair.a) and torch.equal(op[ARMS[a][0]].y,pair.y)
               for a,pair in op.items()}
        run.write("valid",phase=phase,details=details,equal=equal)
        assert all(t["ok"] for t in details.values()) and all(equal.values())

    for a,f in graphs.items():
        op[a].poison()
        f()
    verify("first")
    if not smoke:
        for phase in run.order(PREP):
            for obj in op.values():
                obj.poison()
            run.bench(graphs,phase,blocks=31,prep=PREP[phase])
            verify(phase)
    last=signature([x])
    assert first==last
    run.write("finish",flat=last,elapsed=sync_time()-start)


@torch.inference_mode()
def main(group,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    check()
    builds=libraries(local=True)
    codes=read(RESULTS/"bounds_machine.csv")
    lookup=machine(codes)
    jobs=schedule(group,r)
    with session(folder/f"{group}-{r}.jsonl.gz",seed(group,r),[str(HERE/t) for t in FILES]) as run:
        dt,n=GROUPS[group]
        device=gpu()
        check_device(device)
        base=make(dict(shape=f"{max(ROWS)}x{n}",count=max(ROWS)*n,dtype=dt),seed(group,r)+795612303)
        initial=signature([base])
        d,meta=commission(base[:5],dict(m=5,k=32,ordered=0))
        run.write("panel",group=group,run=r,smoke=smoke,builds=builds,codes=codes,device=device,
                  cutoff=d,meta=meta,flat=initial)
        print(group,r,"D",d,"limit",meta["active"],"static",meta["static_shared"],flush=True)
        for j,c in enumerate(jobs):
            run.tags=dict(pos=j,index=c["index"],group=group,run=r)
            print(group,r,j,c["shape"],c["ordered"],flush=True)
            measure(run,c,base[:c["m"]],d,lookup,smoke)
        run.tags={}
        last=signature([base])
        assert last==initial
        run.write("complete",count=len(jobs),flat=last,hw=telemetry())
        print("complete",group,r,len(jobs),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--group",choices=GROUPS,required=True)
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.group,a.run,a.smoke,a.out)
