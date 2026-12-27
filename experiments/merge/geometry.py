"""Exact-grid ablations of two preselected indexing changes, on a single device."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import BASE,FILES,FW,bind,digest,dnn,manifest,stamp,submit
from .framework_data import guard,tensors
from .framework_check import signature
from .fw_variant_load import library,validate as variants
from .geometry_check import descriptor,verify_nodes
from .geometry_design import ARMS,PRS,SCHEDULES,order,seed,value_seed,verify

ROOT=RESULTS/"geometry"
CODE=FILES+("geometry.py","geometry_design.py","geometry_check.py","geometry_grid.csv","GEOMETRY.md",
            "burst.py","burst_design.py","framework_check.py","fw_variant.py","fw_variant_load.py")


def full_digest(t):
    return sha256(t.reshape(-1).contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def logical(c,t,gold):
    if c["panel"]!="common":
        return {}
    ids=t["ids"]
    if c["pr"]==72623:
        ids=ids[:,0]*c["n"]+ids[:,1]
    assert ids.dtype==torch.int32 and ids.shape==(c["k"],)
    return dict(x=full_digest(t["x"].float()),ids=full_digest(ids),y=full_digest(gold["y"].float()))


def evaluate(run,c,stream,handle,smoke):
    start=sync_time()
    original,gold,_=tensors(c)
    expected=gold["y"]
    assert expected.numel()==c["size"] and bool(torch.isfinite(expected).all())
    match=logical(c,original,gold)
    guards=[]
    inputs={k:guard(t,guards).copy_(t) for k,t in original.items()}
    outs,temps,direct=bind(c,inputs,gold,guards,stream,handle)
    key=stamp(inputs)
    arms={a:outs[a if a in BASE else "new"]["y"] for a in ARMS}
    address=arms["new"].data_ptr()
    assert all(arms[a].data_ptr()==address for a in ARMS[2:])
    assert address%16==inputs["x"].data_ptr()%16==0

    def safe():
        return (all(torch.equal(t,original[k]) for k,t in inputs.items()) and
                all(bool((torch.cat([g for g in guards if g.dtype==dt])==25).all())
                    for dt in sorted({s.dtype for s in guards},key=str)))

    def exact(a,f):
        arms[a].fill_(torch.nan)
        f()
        return torch.equal(arms[a],expected)

    assert exact("old",direct["old"])
    first,parent=capture(direct["old"],1)
    oldg,oldb,_,_=descriptor(parent)
    assert exact("old",first)
    changed=library("geometry",c["pr"],"new")
    for code,a in enumerate(ARMS[3:]):
        params=FW.from_buffer_copy(direct["new"].args[1])
        params.flags,params.groups,params.mode=code,oldg,oldb
        assert (params.x,params.ids,params.y)==(inputs["x"].data_ptr(),inputs["ids"].data_ptr(),address)
        direct[a]=partial(submit,changed.fw_launch,params)
    initial={a:exact(a,direct[a]) for a in run.order(ARMS)}
    intact=safe()
    run.write("check",stage="direct",exact=initial,safe=intact)
    assert all(initial.values()) and intact
    prepared=sync_time()
    graphs,traces={},{}
    for phase in run.order(SCHEDULES):
        names,count,_=SCHEDULES[phase]
        ns,gs,ok={},{},{}
        for a in run.order(names):
            gs[a],ns[a]=capture(direct[a],count)
            ok[a]=exact(a,gs[a])
        intact=safe()
        run.write("check",stage="before_"+phase,exact=ok,safe=intact)
        assert all(ok.values()) and intact
        traces[phase],graphs[phase]=ns,gs
    assert signature(parent,True)==signature(traces["cold"]["old"],True)
    verify_nodes(c,traces["cold"],traces["eight"])
    run.write("setup",traces=traces,input_prefix=key,matched=match,same_output=True,
              prepare_s=prepared-start,elapsed=sync_time()-start)
    if not smoke:
        for phase in run.order(SCHEDULES):
            names,count,prep=SCHEDULES[phase]
            for a in BASE:
                arms[a].fill_(torch.nan)
            run.bench(graphs[phase],phase,blocks=31,prep=prep,calls=count)
            last={a:torch.equal(arms[a],expected) for a in BASE}
            assert all(last.values()) and safe()
            ok={a:exact(a,graphs[phase][a]) for a in run.order(names)}
            intact=safe()
            run.write("check",stage="after_"+phase,exact=ok,terminal=last,safe=intact)
            assert all(ok.values()) and intact
    run.write("finish",elapsed=sync_time()-start)


@torch.inference_mode()
def main(pr,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    verify()
    base=[item for item in manifest() if int(item["pr"]) in PRS]
    builds=variants("geometry",on_device=True)
    schedule=order(pr,r)
    with session(folder/f"{pr}-{r}.jsonl.gz",seed(pr,r),[str(HERE/f) for f in CODE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,version):
            run.write("change",pr=pr,run=r,smoke=smoke,baseline=base,builds=builds,cudnn=version,
                      sm_count=torch.cuda.get_device_properties(0).multi_processor_count)
            for pos,c in enumerate(schedule):
                init=value_seed(c,r)
                torch.manual_seed(init)
                run.tags=dict(run=r,pr=pr,index=c["index"],pos=pos)
                run.write("case",params=c,input_seed=init)
                if smoke or pos%10==0:
                    print("case",pr,r,pos,c["index"],c["size"],flush=True)
                evaluate(run,c,stream,handle,smoke)
        run.tags={}
        run.write("complete",count=len(schedule),hw=telemetry())
        print("complete",pr,r,len(schedule),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pr",type=int,choices=PRS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    main(a.pr,a.run,a.smoke,a.out)
