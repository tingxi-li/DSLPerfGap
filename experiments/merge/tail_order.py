"""Replay one graph on order-only permutations with all arguments held fixed."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import FILES,bind,dnn,manifest
from .framework_check import validate
from .framework_data import guard
from .tail_order_design import (ARMS,ORDERS,PREP,PRS,check,digest,inputs,schedule,
                                 seed,winners)

ROOT=RESULTS/"tail_order"
SOURCE=FILES+("TAIL_ORDER.md","tail_order.py","tail_order_design.py","tail_order_grid.csv",
              "framework_check.py","framework_exec_protocol.sha256","burst.py","../pilot/common.py")


def place(run,x,bank,replays,phase):
    """Interleave all 12 schedules. Change the input outside the timed events."""
    names={f"{v}_{a}":(v,a) for v in ORDERS for a in ARMS}
    order=[run.order(names) for _ in range(31)]
    count=len(names)*31
    while len(run.events)<count:
        pair=tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for event in pair:
            event.record()
        run.events.append(pair)
    for _ in range(3):
        for name in run.order(names):
            v,a=names[name]
            x.copy_(bank[v])
            replays[a]()
    events=iter(run.events)
    start=sync_time()
    torch.cuda._sleep(10000000)
    for i,name in enumerate(key for row in order for key in row):
        v,a=names[name]
        first,last=next(events)
        x.copy_(bank[v])
        if PREP[phase]=="evict":
            run.scratch.fill_((i+1)%251)
        else:
            replays[a]()
        first.record()
        replays[a]()
        last.record()
    stop=sync_time()
    values={a:[] for a in names}
    for name,(first,last) in zip((k for row in order for k in row),run.events,strict=True):
        values[name].append(round(first.elapsed_time(last)*1000,6))
    run.write("time",phase=phase,inner=1,prep=PREP[phase],samples=values,order=order,
              wall_s=stop-start,hw=telemetry())


def buffers(c,r):
    x=inputs(c["m"],c["n"],r)
    idx,top=winners(x["rise"],c["k"])
    def gpu(t):
        y=torch.from_numpy(t).cuda()
        return y.t().contiguous() if c["pr"]==30403 else y
    ref={"a":gpu(idx)}
    if c["pr"]!=10009:
        ref["y"]=gpu(top)
    bank={k:gpu(t) for k,t in x.items()}
    return ref,bank,dict(x={k:digest(v) for k,v in x.items()},index=digest(idx),values=digest(top))


def measure(run,c,assets,stream,handle,smoke):
    start=sync_time()
    gold,bank,marks=assets
    guards=[]
    x=guard(bank["rise"],guards)
    outputs,workspace,launch=bind(c,{"x":x},gold,guards,stream,handle)
    assert set(launch)==set(ARMS)
    run.write("case",params=c,hashes=marks)

    def verify(stage,fns):
        valid=True
        records={}
        for v in run.order(ORDERS):
            x.copy_(bank[v])
            checked={}
            for a in run.order(ARMS):
                for buf in outputs[a].values():
                    buf.fill_(-32)
                fns[a]()
                correct={k:torch.equal(t,gold[k]) for k,t in outputs[a].items()}
                checked[a]=dict(matches=correct,intact=torch.equal(x,bank[v]))
                valid=valid and all(correct.values()) and checked[a]["intact"]
            records[v]=checked
        safe=all(bool((torch.cat([s for s in guards if s.dtype==dt])==25).all())
                 for dt in sorted({s.dtype for s in guards},key=str))
        run.write("check",stage=stage,valid=valid and safe,safe=safe,versions=records)
        return valid and safe

    if not verify("direct",launch):
        run.write("finish",valid=False,elapsed=sync_time()-start)
        return False
    graphs,nodes={},{}
    for a in run.order(ARMS):
        graphs[a],nodes[a]=capture(launch[a],1)
    sig=validate(c,nodes)
    run.write("setup",nodes=nodes,signatures=sig,setup=sync_time()-start)
    valid=verify("captured",graphs)
    if valid and not smoke:
        for phase in run.order(PREP):
            place(run,x,bank,graphs,phase)
            valid=verify(phase,graphs) and valid
    assert all(digest(t.cpu().numpy())==marks["x"][v] for v,t in bank.items())
    run.write("finish",valid=valid,elapsed=sync_time()-start)
    return valid


@torch.inference_mode()
def main(p,r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    check()
    jobs=schedule(p,r)
    build=manifest()
    with session(out/f"{p}-{r}.jsonl.gz",seed(p,r),[str(HERE/t) for t in SOURCE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        failures=[]
        with dnn(stream) as (handle,version):
            run.write("panel",pr=p,run=r,smoke=smoke,builds=build,cudnn=version)
            for pos,c in enumerate(jobs):
                run.tags=dict(run=r,pr=p,index=c["index"],pos=pos)
                print(p,r,pos,c["m"],c["n"],c["k"],flush=True)
                if not measure(run,c,buffers(c,r),stream,handle,smoke):
                    failures.append(c["index"])
        run.tags={}
        run.write("complete",count=len(jobs),failures=failures,hw=telemetry())
        print("complete",p,r,len(jobs),"failures",failures,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,choices=PRS,required=True)
    parser.add_argument("--run",type=int,choices=(0,1,2),required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    main(args.pr,args.run,args.smoke,args.out)
