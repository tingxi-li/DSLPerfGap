"""Interleaved whole-model inference on eight real resident inputs at a time."""
from argparse import ArgumentParser
import gc
from itertools import groupby
from pathlib import Path

import torch
import tvm_ffi

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .mix_design import ARMS,AXIS,B,MODELS,PR,SETS,SHAPES,VALUES,order,route,seed,trials
from .mix_graphs import inputs,fingerprint

FILES=("MIX.md","mix_design.py","mix_inputs.py","mix_inputs.csv","mix_forecasts.csv","mix_forward.py",
       "mix_graphs.py","site_assets.py","models.py","sites.py","air_build.py","air.py","decode_step.py",
       "attention_scope.py","kv_git.py","kv_git_build.py","locked.sh","lineage_loader.py","gems_loader.py")
CODE=[str(HERE/k) for k in FILES]+["group_norm.py","vision_assets.py","paged.py","decode.py","kv.py"]


def choices(row):
    return {arm:[route(arm,t) for _,t in row["sequence"]] for arm in row["order"]}


def plan(z,bank):
    runs=choices(z)
    return [(arm,[bank[i,t].graphs[k][0] for (i,t),k in zip(z["sequence"],runs[arm],strict=True)])
            for arm in z["order"]]


def invoke(tasks):
    for fn in tasks:
        fn()


def events():
    group=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
           for _ in range(len(SHAPES)*len(ARMS))]
    for a,b in group:
        a.record()
        b.record()
    torch.cuda.synchronize()
    return group


def preflight(pred,bank):
    for t in pred:
        if t["shift"] or t["k"] not in (0,4,8):
            continue
        for _,funcs in plan(t,bank):
            invoke(funcs)


def measurements(run,bank,group,schedule):
    # Construct all task lists before the event pairs. No intermediate timers.
    for index,period in groupby(schedule,key=lambda r:r["shift"]):
        rounds=[(t,plan(t,bank)) for t in period]
        assert len(rounds)==len(SHAPES)
        i=0
        start=sync_time()
        torch.cuda._sleep(600000)
        for _,tasks in rounds:
            for _,funcs in tasks:
                a,b=group[i]
                i+=1
                a.record()
                invoke(funcs)
                b.record()
        duration=sync_time()-start
        wall=telemetry()
        assert i==len(group) and not wall["other"]
        i=0
        for row,spec in rounds:
            obs={}
            for name,_ in spec:
                a,b=group[i]
                i+=1
                obs[name]=round(a.elapsed_time(b)*1000,6)
            run.write("time",phase="sequence",**row,choice=choices(row),samples=obs,inner=B)
        run.write("clock",shift=index,wall_s=duration,hw=wall)


@torch.inference_mode()
def main(model,r,dest,smoke):
    output=dest/f"{model}-{r}.jsonl.gz"
    with session(output,seed(model,r),CODE) as run,tvm_ffi.use_torch_stream():
        run.tags=dict(model=model,pr=PR[model],run=r)
        torch.cuda.reset_peak_memory_stats()
        cls,net,op,info,groups=inputs(model,r)
        run.write("configuration",**info,axis=AXIS[model],values=VALUES[model],group_order=order(model,r),
                  smoke=smoke,stream=tvm_ffi.__version__)
        print("Mix",model,r,"prepared",sync_time()-run.t0,flush=True)
        bank={}
        timers=None if smoke else events()
        for group in order(model,r):
            run.tags.update(group=group)
            start=sync_time()
            values=groups[group]
            if not bank:
                for i,j in run.order([(i,j) for i in range(B) for j in range(2)]):
                    run.tags.update(slot=i,endpoint=j)
                    bank[i,j]=cls(run,net,values[i],j,op)
                del run.tags["slot"],run.tags["endpoint"]
            else:
                for (i,_),p in bank.items():
                    p.update(values[i])
            before={(i,j):fingerprint(p.static) for (i,j),p in bank.items()}
            for (i,_),p in bank.items():
                p.validate(i,"before")
            run.write("resident",inputs=[fingerprint(v) for v in values],seconds=sync_time()-start,
                      data=[dict(slot=i,endpoint=t,sha=v) for (i,t),v in before.items()],
                      hw=telemetry())
            schedule=list(trials(model,r,group))
            preflight(schedule,bank)
            if not smoke:
                measurements(run,bank,timers,schedule)
            for step in ("last","after"):
                for (i,_),p in bank.items():
                    p.validate(i,step)
            assert before=={key:fingerprint(p.static) for key,p in bank.items()}
            run.write("complete",constant=True,allocated=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("Set",model,r,group,round(sync_time()-start,2),round(torch.cuda.max_memory_allocated()/2**30,2),
                  flush=True)
            gc.collect()
        assert len(bank)==2*B and len(groups)==SETS
        del run.tags["group"]
        run.write("end",hw=telemetry())
        print("Complete",model,r,round(sync_time()-run.t0,2),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"mix")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    assert not args.smoke or args.out.resolve()!=(RESULTS/"mix").resolve()
    main(args.model,args.run,args.out,args.smoke)
