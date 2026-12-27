"""T. Compare graph schedules and randomize the preceding implementation."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .chain_tasks import TASKS,historical
from .lm import capture
from .predecessor_design import (BLOCKS,BODY,COUNT,DESIGNS,conditions,
                                 ident,schedule,seed,sequence)

FILES=("predecessor.py","predecessor_design.py","PREDECESSOR.md","chain_design.py",
       "chain_tasks.py","driver_graph.py","aten.py","aten_design.py","aten_grid.csv",
       "aten_build.py","lanes.py","lanes_design.py","lanes_inputs.py","lanes_grid.csv",
       "lanes_build.py","lm.py","lm_inputs.py","lm_design.py","lm_grid.csv","lm_extract.py",
       "lm_modules.csv")


def prepare(run,task,graphs,p):
    # Use identical buffer values for every imposed predecessor and every target.
    if p:
        task.reset()
        run.scratch.fill_(87)
        graphs["prior_"+p]()
    task.reset()
    run.scratch.fill_(135)


def bench(run,task,graphs,events,phase,rows):
    for _ in range(3):
        for k in run.order(BODY):
            task.reset()
            graphs[k]()
    t0=sync_time()
    torch.cuda._sleep(10000000)
    i=0
    for row in rows:
        for p,k in row:
            prepare(run,task,graphs,p)
            a,b=events[i]
            i+=1
            a.record()
            graphs[k]()
            b.record()
    duration=sync_time()-t0
    assert i==BLOCKS*COUNT[phase]
    samples={ident(p,k):[] for p,k in rows[0]}
    for i,(p,k) in enumerate(t for row in rows for t in row):
        a,b=events[i]
        samples[ident(p,k)].append(round(a.elapsed_time(b)*1000,6))
    run.write("time",phase=phase,samples=samples,order=rows,wall_s=duration,hw=telemetry())


def setting(run,study,q,r,ops,events,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    task=TASKS[study](q,r,ops)
    order,phases,plan=schedule(study,q,r)
    run.write("case",q=q,draw=DESIGNS[study].draw(q,r),payload=task.payload,capture=order,phases=phases)
    graphs,nodes={},{}
    for k in order:
        fn=task.calls[BODY[k]]
        for _ in range(3):
            task.reset()
            fn()
        sync_time()
        task.reset()
        graphs[k],nodes[k]=capture(fn)
    assert all(nodes[k]==nodes[BODY[k]] for k in BODY)
    run.write("setup",nodes=nodes,allocated=torch.cuda.memory_allocated())

    def check(when):
        checks={}
        for p,k in run.order(list(conditions())):
            prepare(run,task,graphs,p)
            checks[ident(p,k)]=task.check(graphs[k]())
        intact=task.intact()
        ok=intact and all(t["valid"] for t in checks.values())
        run.write("check",stage=when,valid=ok,intact=intact,checks=checks)
        return ok

    passed=check("before")
    if passed and not smoke:
        for ph in phases:
            bench(run,task,graphs,events,ph,plan[ph])
    ok=check("after") and passed
    run.write("finish",valid=ok,elapsed=sync_time()-start,hw=telemetry())
    return ok


@torch.no_grad()
def main(args):
    study,r=args.source,args.run
    cases=sequence(study,r)
    prs=sorted({q["pr"] for q in cases})
    ops,builds={},{}
    for p in prs:
        builds[str(p)],ops[p]=historical(study,p)
    with session(args.out/f"{study}-{r}.jsonl.gz",seed(study,r),[HERE/t for t in FILES]) as run:
        run.write("configuration",source=study,run=r,smoke=args.smoke,builds=builds,versions=prs)
        events=[]
        if not args.smoke:
            for _ in range(BLOCKS*max(COUNT.values())):
                pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                for e in pair:
                    e.record()
                events.append(pair)
        invalid=[]
        for j,q in enumerate(cases):
            run.tags=dict(pr=q["pr"],index=q["index"],run=r,position=j)
            if not setting(run,study,q,r,ops[q["pr"]],events,args.smoke):
                invalid.append([q["pr"],q["index"]])
            if j%5==0:
                print("Predecessor",study,r,j+1,len(cases),q["pr"],q["index"],invalid,flush=True)
        run.tags={}
        run.write("complete",n=len(cases),invalid=invalid)
        print("Complete",study,r,len(cases),"invalid",invalid)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--source",choices=DESIGNS,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"predecessor")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
