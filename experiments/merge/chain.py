"""Q. Exercise one common captured body in four timing regimes."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .chain_design import ARMS,BLOCKS,DESIGNS,PHASES,length,seed,sequence
from .chain_driver import chain
from .chain_tasks import TASKS,historical
from .driver_graph import launches

FILES=("chain.py","chain_driver.py","chain_tasks.py","chain_design.py","CHAIN.md","driver_graph.py",
       "aten.py","aten_design.py","aten_grid.csv","aten_build.py","lanes.py","lanes_design.py",
       "lanes_inputs.py","lanes_grid.csv","lanes_build.py","lm_inputs.py","lm_design.py","lm_grid.csv",
       "lm_extract.py","lm_modules.csv")


def bench(run,task,steps,events):
    plan=[]
    for _ in range(BLOCKS):
        # Keep arm pairs together. Randomize which of the four regimes comes first.
        plan.append([(ph,arm) for ph in run.order(PHASES) for arm in run.order(ARMS)])
    t0=sync_time()
    torch.cuda._sleep(10000000)
    i=0
    for row in plan:
        for ph,k in row:
            task.reset()
            run.scratch.fill_(i%251)
            if ph.startswith("warm"):
                steps[1,k]()
            a,b=events[i]
            i+=1
            a.record()
            steps[length(ph),k]()
            b.record()
    duration=sync_time()-t0
    samples={ph:{k:[] for k in ARMS} for ph in PHASES}
    for i,(ph,k) in enumerate(z for row in plan for z in row):
        a,b=events[i]
        samples[ph][k].append(round(a.elapsed_time(b)*1000,6))
    # Store total time. Offline analysis divides by the actual chain length.
    run.write("time",samples=samples,order=plan,wall_s=duration,hw=telemetry())


def setting(run,source,q,r,ops,events,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    task=TASKS[source](q,r,ops)
    run.write("case",q=q,draw=DESIGNS[source].draw(q,r),payload=task.payload)
    bodies,held,nodes={},{},{}
    for k in run.order(ARMS):
        for _ in range(3):
            task.reset()
            task.calls[k]()
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        held[k]=task.calls[k]()
        g.capture_end()
        bodies[k]=g
        nodes[k]=launches(g)
    assert nodes["old"]==nodes["aa"]
    stream=torch.cuda.current_stream().cuda_stream
    with ExitStack() as ctx:
        steps={}
        for n in run.order([1,16]):
            for k in run.order(ARMS):
                steps[n,k]=ctx.enter_context(chain(bodies[k],stream,n))
        run.write("setup",nodes=nodes,children=[1,16],edges=[0,15])
        def check(when):
            checks={}
            for n in run.order([1,16]):
                current={}
                for k in run.order(ARMS):
                    task.reset()
                    steps[n,k]()
                    current[k]=task.check(held[k])
                checks[str(n)]=current
            intact=task.intact()
            ok=intact and all(v["valid"] for z in checks.values() for v in z.values())
            run.write("check",stage=when,valid=ok,intact=intact,checks=checks)
            return ok

        passed=check("before")
        if passed and not smoke:
            bench(run,task,steps,events)
        ok=check("after") and passed
        sync_time()
    run.write("finish",valid=ok,elapsed=sync_time()-start,hw=telemetry())
    return ok


@torch.no_grad()
def main(args):
    source,r=args.source,args.run
    jobs=sequence(source,r)
    prlist=sorted({q["pr"] for q in jobs})
    ops={}
    builds={}
    for p in prlist:
        builds[str(p)],ops[p]=historical(source,p)
    with session(args.out/f"{source}-{r}.jsonl.gz",seed(source,r),[HERE/t for t in FILES]) as run:
        run.write("configuration",source=source,run=r,smoke=args.smoke,builds=builds,versions=prlist)
        events=[]
        if not args.smoke:
            for _ in range(BLOCKS*len(ARMS)*len(PHASES)):
                pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                for e in pair:
                    e.record()
                events.append(pair)
        invalid=[]
        for j,q in enumerate(jobs):
            run.tags=dict(pr=q["pr"],index=q["index"],run=r,position=j)
            if not setting(run,source,q,r,ops[q["pr"]],events,args.smoke):
                invalid.append([q["pr"],q["index"]])
            if j%5==0:
                print("Group",source,r,j+1,len(jobs),q["pr"],q["index"],invalid,flush=True)
        run.tags={}
        run.write("complete",n=len(jobs),invalid=invalid)
        print("Complete",source,r,len(jobs),"invalid",invalid)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--source",choices=DESIGNS,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"chain")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
