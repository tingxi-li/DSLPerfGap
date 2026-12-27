"""Same-address intervention on the historical branches of Paddle #45312 and #77098."""
from argparse import ArgumentParser
import ctypes as ct
from functools import lru_cache,partial
from pathlib import Path
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import FW,FILES,binary,dnn,manifest,submit,stamp
from .framework_data import PAD,guard,tensors,result
from .shift import timing
from .unit_dispatch_build import validate,DIRECTORY,TARGETS,TOP,RMS
from .unit_dispatch_design import ARMS,captured,data_seed,order,path,PREP,seed,verify

ROOT=RESULTS/"unit_dispatch"
SOURCE=FILES+("UNIT_DISPATCH.md","unit_dispatch.py","unit_dispatch_grid.csv","unit_dispatch_build.py",
              "unit_dispatch_design.py","framework_check.py","burst.py","shift.py","clean_code.py")


@lru_cache(maxsize=None)
def control(p):
    fn=ct.CDLL(str(DIRECTORY/f"{p}-new/operator.so"),mode=ct.RTLD_LOCAL).fw_launch
    fn.argtypes=[ct.POINTER(FW)]
    fn.restype=ct.c_int
    return fn


def shifted(t,guards,count):
    assert t.ndim==1 and t.element_size()==2 and count in (1,4)
    b=torch.full((PAD+t.numel()+PAD,),25,dtype=t.dtype,device=t.device)
    start=PAD+count
    v=b[start:start+t.numel()]
    guards.extend([b[:start],b[start+t.numel():]])
    assert v.data_ptr()%16==2*count
    return v.copy_(t)


def run_case(run,t,r,stream,handle,smoke):
    begin=sync_time()
    p=t["pr"]
    torch.cuda.manual_seed(data_seed(t,r))
    original,gold,aux=tensors(t)
    guards=[]
    inputs={k:guard(a,guards).copy_(a) for k,a in original.items()}
    out={k:guard(a,guards) for k,a in gold.items()}
    assert all(q.data_ptr()%16==0 for q in (*inputs.values(),*out.values()))
    moves={}
    if p==RMS:
        moves={f"shift{a}":shifted(inputs["scale"],guards,a) for a in (1,4)}
    views={arm:FW(stream=stream,handle=handle,**{k:v.data_ptr() for k,v in {**inputs,**out}.items()},
                  m=t["m"],n=t["n"],inner=1,k=t["k"],groups=1,type=0 if p==TOP else 2,mode=t["mode"])
           for arm in ARMS[p]}
    direct={}
    for arm,q in views.items():
        if arm in moves:
            q.scale=moves[arm].data_ptr()
        if arm in ("old","aa"):
            fn=binary(p,"old")
        elif arm=="new" or arm in moves:
            fn=binary(p,"new")
        else:
            q.flags={"copy":0,"four":1,"split":2,"c1":1,"c2":2,"c5":5}[arm]
            fn=control(p)
        direct[arm]=partial(submit,fn,q)
    for field,_ in FW._fields_:
        if field!="flags":
            assert len({getattr(q,field) for a,q in views.items() if field!="scale" or a not in moves})==1
    run.write("case",params=t,input_seed=data_seed(t,r),signature=stamp(inputs),shared=True,
              scale_alignment={a:q.scale%16 for a,q in views.items()} if moves else {},
              flags={a:q.flags for a,q in views.items()})

    def check(stage,fn):
        verified={}
        saved={}
        equal={}
        for arm in run.order(fn):
            for y in out.values():
                y.fill_(torch.nan if y.is_floating_point() else -111)
            fn[arm]()
            verified[arm]=result(t,out,gold,aux)
            family=path(t,arm)
            if family in saved:
                equal[arm]=all(torch.equal(v.view(torch.uint8),saved[family][k].view(torch.uint8))
                               for k,v in out.items())
            else:
                saved[family]={k:v.clone() for k,v in out.items()}
        safe=all(bool((torch.cat([x for x in guards if x.dtype==d])==25).all()) for d in {v.dtype for v in guards})
        intact=all(torch.equal(v,original[k]) for k,v in inputs.items()) and all(
               torch.equal(y,original["scale"]) for y in moves.values())
        valid=safe and intact and all(equal.values()) and all(v["valid"] for v in verified.values())
        run.write("check",stage=stage,valid=valid,intact=intact,guards=safe,equal=equal,checks=verified)
        return valid

    valid=check("direct",direct)
    graphs,nodes={},{}
    for a in run.order(direct):
        graphs[a],nodes[a]=capture(direct[a],1)
    run.write("setup",nodes=nodes,paths=captured(t,nodes),elapsed=sync_time()-begin)
    valid=check("captured",graphs) and valid
    if valid and not smoke:
        for phase in run.order(PREP):
            timing(run,graphs,("edit",),lambda _:None,31,phase,PREP[phase])
            valid=check(phase,graphs) and valid
    run.write("finish",valid=valid,elapsed=sync_time()-begin)
    return valid


@torch.inference_mode()
def main(p,r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    verify()
    historical=[x for x in manifest() if x["pr"]==str(p)]
    built,text=validate(device=True)
    tests=order(p,r)
    errors=[]
    with session(out/f"{p}-{r}.jsonl.gz",seed(p,r),[str(HERE/name) for name in SOURCE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,v):
            run.write("panel",pr=p,run=r,smoke=smoke,cudnn=v,builds=historical,controls=built,sections=text)
            for i,t in enumerate(tests):
                run.tags=dict(pr=p,run=r,pos=i,index=t["index"])
                print(p,r,i,t["m"],t["n"],t["k"],flush=True)
                if not run_case(run,t,r,stream,handle,smoke):
                    errors.append(t["index"])
        run.tags={}
        run.write("complete",count=len(tests),failures=errors,hw=telemetry())
        print("complete",p,r,len(tests),errors,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--pr",type=int,choices=TARGETS,required=True)
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.pr,a.run,a.smoke,a.out)
