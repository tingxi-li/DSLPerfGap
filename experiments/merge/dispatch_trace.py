"""R. LMDeploy #4529 over full routed prefill and each consecutive decode step."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .dispatch_trace_design import ARMS,BLOCKS,FAMILIES,PHASES,PR,SWEEPS,array,design,order,seed
from .dispatch_trace_ops import graph,peak_layers,receipts
from .dispatch_trace_source import bind,check

FILES=("dispatch_trace.py","dispatch_trace_ops.py","dispatch_trace_source.py","dispatch_trace_design.py",
       "dispatch_trace_grid.csv","dispatch_trace_variants.csv","DISPATCH_TRACE.md","lm_extract.py",
       "lm_modules.csv","lm_frame.py","lm_pairs.csv","trace_design.py","trace_assets.py",
       "trace_groups.csv","trace_sources.csv","driver_graph.py")


def steps(run,x,target,methods,events):
    total=len(x)*len(ARMS)
    while len(events)<total:
        pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
        for event in pair:
            event.record()
        events.append(pair)
    for sweep in range(SWEEPS):
        schedule=[run.order(ARMS) for _ in range(len(x))]
        start=sync_time()
        torch.cuda._sleep(10000000)
        i=0
        for z,row in zip(x.unbind(),schedule,strict=True):
            target.copy_(z)
            for k in row:
                run.scratch.fill_(i%251)
                a,b=events[i]
                i+=1
                a.record()
                methods[k]()
                b.record()
        elapsed=sync_time()-start
        times={k:[] for k in ARMS}
        for i,k in enumerate(k for row in schedule for k in row):
            a,b=events[i]
            times[k].append(round(a.elapsed_time(b)*1000,6))
        run.write("time",phase="decode",sweep=sweep,prep="evict",inner=1,
                  samples=times,order=schedule,wall_s=elapsed,hw=telemetry())


def measure(run,q,phase,raw,ops,events,smoke,watermark):
    sync_time()
    torch.cuda.empty_cache()
    start=sync_time()
    arr=torch.from_numpy(raw).cuda()
    x=(arr.transpose(0,1).contiguous().unsqueeze(0) if phase=="prefill" else arr.unsqueeze(2))
    target=x[0].clone()
    e=q["experts"]
    run.write("case",q=q,phase=phase,layout=list(x.shape),stride=list(target.stride()))
    peak_layers(run,ops,target,e,watermark)
    methods,outputs,nodes={},{},{}
    for k in run.order(ARMS):
        methods[k],outputs[k],nodes[k]=graph(ops[k],target,e)
    assert nodes["old"]==nodes["aa"]
    run.write("setup",nodes=nodes)
    good=receipts(run,x,target,e,methods,outputs,"before")
    target.copy_(x[0])
    if good and not smoke:
        if phase=="prefill":
            run.bench(methods,phase,blocks=BLOCKS,prep="evict")
        else:
            steps(run,x,target,methods,events)
    good=receipts(run,x,target,e,methods,outputs,"after") and good
    intact=torch.equal(arr.cpu(),torch.from_numpy(raw)) and torch.equal(target,x[-1])
    watermark[0]=max(watermark[0],torch.cuda.max_memory_allocated())
    run.write("finish",valid=good and intact,intact=intact,elapsed=sync_time()-start,
              peak=watermark[0],hw=telemetry())
    return good and intact


@torch.no_grad()
def main(args):
    k,r=args.model,args.run
    sets=list(array(k,r))
    assert [q for q,_ in sets]==design(k,r)
    builds,ops=bind()
    events=[]
    watermark=[0]
    with session(args.out/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/f for f in FILES]) as run:
        run.write("configuration",pr=PR,model=k,run=r,smoke=args.smoke,builds=builds,variants=check())
        failed=[]
        for pos,j in enumerate(order(k,r)):
            q,seq=sets[j]
            for index,ph in enumerate(run.order(PHASES)):
                run.tags=dict(run=r,model=k,position=pos,request=j,part=index)
                if not measure(run,q,ph,seq[ph],ops,events,args.smoke,watermark):
                    failed.append([j,ph])
                print(k,r,q["domain"],j,ph,q[ph],failed,round(watermark[0]/2**30,3),flush=True)
        run.tags={}
        run.write("complete",n=2*len(sets),failures=failed,peak=watermark[0])
        print("Complete",k,r,len(sets),failed)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",required=True,choices=FAMILIES)
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"dispatch_trace")
    main(p.parse_args())
