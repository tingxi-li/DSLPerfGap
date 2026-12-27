"""Change rank metadata, hold every byte and the sorted-output requirement fixed."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import FW,binary,bind,dnn,manifest,submit,capacity
from .framework_data import guard
from .pd_rank_build import FIX,manifest as history
from .pd_rank_design import ORDERS,PREP,arguments,confirm,schedule,seed,values
from .shift import timing
from .tail_order import SOURCE

ROOT=RESULTS/"pd_rank"
FILES=SOURCE+("PD_RANK.md","pd_rank.py","pd_rank_build.py","pd_rank_design.py",
              "warper_design.py","shift.py","shift_protocol.sha256","tail_order_protocol.sha256")


def trial(run,t,r,stream,handle,smoke):
    start=sync_time()
    c=arguments(t)
    raw,want,checks=values(t["n"],t["k"],r)
    run.write("case",params=t,hashes=checks)
    original=torch.from_numpy(raw).cuda()
    guards=[]
    x=guard(original,guards).copy_(original)
    ref={a:torch.from_numpy(v).cuda() for a,v in want.items()}
    out,work,original_call=bind(c,dict(x=x),ref,guards,stream,handle)
    out["landed"]=out["new"]
    out["historical"]=out["old"]
    out["old"]={a:guard(v,guards) for a,v in ref.items()}
    workspace=guard(torch.empty(capacity(c),device="cuda",dtype=torch.uint8),guards).zero_()
    direct={"historical":original_call["old"],"landed":original_call["new"]}
    for name,dims in (("old",2),("aa",2),("new",1),("outer",3)):
        buffer=out["aa"] if name=="aa" else out["old"]
        temp=work["aa"] if name=="aa" else workspace
        out[name]=buffer
        args=FW(stream=stream,handle=handle,x=x.data_ptr(),y=buffer["y"].data_ptr(),a=buffer["a"].data_ptr(),
                workspace=temp.data_ptr(),workspace_bytes=temp.numel(),type=0,mode=1,groups=1,inner=1,
                m=1,n=t["n"],k=t["k"],flags=dims)
        direct[name]=partial(submit,binary(FIX,"new"),args)
    assert all(len({getattr(direct[a].args[1],key) for a in ("old","outer","new")})==1
               for key,f in FW._fields_ if key!="flags")
    assert all(getattr(direct["aa"].args[1],key)!=getattr(direct["old"].args[1],key)
               for key in ("y","a","workspace"))

    def verify(stage,items):
        table={}
        for a in run.order(ORDERS):
            for v in out[a].values():
                v.fill_(-37)
            items[a]()
            table[a]=dict(ids=torch.equal(out[a]["a"],ref["a"]),
                          scores=torch.equal(out[a]["y"],ref["y"]),untouched=torch.equal(original,x))
        safe=all(bool((torch.cat([v for v in guards if v.dtype==d])==25).all()) for d in {v.dtype for v in guards})
        valid=safe and all(all(q.values()) for q in table.values())
        run.write("check",stage=stage,details=table,safe=safe,valid=valid)
        return valid
    valid=verify("direct",direct)
    graphs,nodes={},{}
    for a in run.order(ORDERS):
        graphs[a],nodes[a]=capture(direct[a],1)
    marks=confirm(t,nodes)
    run.write("setup",nodes=nodes,signatures=marks,elapsed=sync_time()-start,same_address=True)
    valid=verify("captured",graphs) and valid
    if valid and not smoke:
        for mode in run.order(PREP):
            timing(run,graphs,("rank",),lambda _:None,31,mode,PREP[mode])
            valid=verify(mode,graphs) and valid
    run.write("finish",valid=valid,elapsed=sync_time()-start)
    return valid


@torch.inference_mode()
def main(r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    builds=manifest()
    spec=history(on_device=True)
    jobs=schedule(r)
    errors=[]
    with session(out/f"{FIX}-{r}.jsonl.gz",seed(r),[str(HERE/t) for t in FILES]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,v):
            run.write("panel",pr=FIX,run=r,smoke=smoke,builds=builds,fix=spec,cudnn=v)
            for pos,t in enumerate(jobs):
                run.tags=dict(pr=FIX,run=r,pos=pos,index=t["index"])
                print(FIX,r,pos,t["n"],t["k"],flush=True)
                if not trial(run,t,r,stream,handle,smoke):
                    errors.append(t["index"])
        run.tags={}
        run.write("complete",count=len(jobs),failures=errors,hw=telemetry())
        print("complete",len(jobs),errors,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.run,a.smoke,a.out)
