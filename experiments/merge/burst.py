"""Matched one-call and eight-call CUDA graph experiments on the same buffers."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst_design import GROUPS,SCHEDULES,compare_nodes,order,seed,values
from .driver_graph import launches
from .framework import BASE,FILES,MANIFEST,bind,digest,dnn,manifest,stamp
from .framework_data import guard,result,tensors,stride_failure

SOURCE=FILES+("burst.py","burst_design.py","framework_check.py","BURST.md")
ROOT=RESULTS/"burst"


def capture(fn,n):
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    for _ in range(n):
        fn()
    g.capture_end()
    g.instantiate()
    return g.replay,launches(g)


def evaluate(run,c,stream,handle,smoke):
    start=sync_time()
    assert not stride_failure(c)
    original,gold,aux=tensors(c)
    guards=[]
    inputs={k:guard(t,guards).copy_(t) for k,t in original.items()}
    outs,temps,direct=bind(c,inputs,gold,guards,stream,handle)
    fingerprint=stamp(inputs)

    def poison():
        for group in outs.values():
            for y in group.values():
                y.fill_(torch.nan if y.is_floating_point() else -128)

    def check(stage):
        q={a:result(c,t,gold,aux) for a,t in outs.items()}
        equal={k:torch.equal(v,outs["aa"][k]) for k,v in outs["old"].items()}
        intact=all(torch.equal(t,original[k]) for k,t in inputs.items())
        safe=all(bool((torch.cat([g for g in guards if g.dtype==dt])==25).all())
                 for dt in sorted({s.dtype for s in guards},key=str))
        ok=intact and safe and all(z["valid"] for z in q.values())
        run.write("check",stage=stage,quality=q,duplicate_equal=equal,guards=safe,intact=intact,valid=ok)
        return ok

    poison()
    for a in run.order(BASE):
        direct[a]()
    if not check("initial"):
        run.write("invalid",reason="initial",input_prefix=fingerprint,elapsed=sync_time()-start)
        return False
    nodes,graphs={},{}
    prepared=sync_time()
    for count in run.order([1,8]):
        ns,gs={},{}
        poison()
        for a in run.order(BASE):
            gs[a],ns[a]=capture(direct[a],count)
            gs[a]()
        nodes[count],graphs[count]=ns,gs
        if not check("captured"+str(count)):
            run.write("invalid",reason="captured"+str(count),nodes=ns,input_prefix=fingerprint,
                      elapsed=sync_time()-start)
            return False
    sig=compare_nodes(c,nodes[1],nodes[8])
    run.write("setup",short=nodes[1],long=nodes[8],signatures=sig,input_prefix=fingerprint,
              prepare_s=prepared-start,elapsed=sync_time()-start)
    valid=True
    if not smoke:
        for phase in run.order(SCHEDULES):
            prep,calls=SCHEDULES[phase]
            poison()
            run.bench(graphs[calls],phase,blocks=31,prep=prep,calls=calls)
            valid=check(phase) and valid
    run.write("finish",valid=valid,elapsed=sync_time()-start)
    return valid


@torch.inference_mode()
def run_all(group,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    build=manifest()
    schedule=order(group,r)
    with session(folder/f"{group}-{r}.jsonl.gz",seed(group,r),[str(HERE/f) for f in SOURCE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        failures=[]
        with dnn(stream) as (handle,version):
            run.write("change",group=group,run=r,smoke=smoke,builds=build,cudnn=version,
                      build_sha256=digest((RESULTS/MANIFEST).read_bytes()))
            for pos,c in enumerate(schedule):
                init=values(c,r)
                torch.manual_seed(init)
                run.tags=dict(run=r,pr=c["pr"],index=c["index"],pos=pos)
                run.write("case",params=c,input_seed=init)
                print("case",group,r,pos,c["pr"],c["index"],flush=True)
                if not evaluate(run,c,stream,handle,smoke):
                    failures.append((c["pr"],c["index"]))
        run.tags={}
        run.write("complete",count=len(schedule),failures=failures,hw=telemetry())
        print("complete",group,r,len(schedule),"failed",failures,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=GROUPS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    run_all(a.group,a.run,a.smoke,a.out)
