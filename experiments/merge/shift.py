"""Shifted-window Softmax on fixed buffers, including the original pre-mask tensor."""
from argparse import ArgumentParser
from importlib.metadata import version
from itertools import islice
import math
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_design import weights
from .build import HERE,RESULTS
from .framework import dnn,manifest
from .framework_check import validate
from .framework_data import KIND,result
from .lm_inputs import signature
from .shift_design import (ARMS,MODELS,TYPES,CHANGES,PHASES,images,levels,seed,sites)
from .shift_observe import record,apply
from .site_assets import images as load_images
from .vision_ops import imagesize,pretrained
from .vtrace import FILES
from .vtrace_call import Trial,gold
from .vtrace_design import config

ROOT=RESULTS/"shift"
SOURCE=FILES+("SHIFT.md","shift.py","shift_design.py","shift_observe.py","shift_sites.csv",
              "vtrace_protocol.sha256","../pilot/common.py")


def timing(run,graphs,variants,update,blocks,phase,prep):
    """One random order across all levels and implementations per block."""
    names={f"{p}_{a}":(p,a) for p in variants for a in graphs}
    orders=[run.order(names) for _ in range(blocks)]
    count=blocks*len(names)
    assert prep in (None,"evict","repeat")
    while len(run.events)<count:
        pair=tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for event in pair:
            event.record()
        run.events.append(pair)
    for _ in range(3):
        for name in run.order(names):
            p,a=names[name]
            update(p)
            graphs[a]()
    sequence=[a for row in orders for a in row]
    start=sync_time()
    torch.cuda._sleep(10000000)
    for i,name in enumerate(sequence):
        p,a=names[name]
        left,right=run.events[i]
        update(p)
        if prep=="evict":
            run.scratch.fill_((i+1)%251)
        if prep=="repeat":
            graphs[a]()
        left.record()
        graphs[a]()
        right.record()
    end=sync_time()
    values={a:[] for a in names}
    for k,(left,right) in zip(sequence,islice(run.events,count),strict=True):
        x=round(left.elapsed_time(right)*1000,6)
        assert x>0 and math.isfinite(x)
        values[k].append(x)
    run.write("time",phase=phase,prep=prep,order=orders,samples=values,inner=1,
              wall_s=end-start,hw=telemetry())


def operands(data,penalties):
    xs={}
    refs={}
    marks={}
    for p in penalties:
        x=apply(*data,p).contiguous()
        y=gold("softmax",dict(x=x))[0]
        xs[p],refs[p]=x,y
        d=x.double()
        cond=(d-d.max(dim=1,keepdim=True).values)<math.log(2.**-126)
        marks[p]=dict(x=signature([x]),gold=signature([y["y"]]),below=int(cond.sum()),
                      rows=int(cond.any(dim=1).sum()),zeros=int((y["y"]==0).sum()))
    return xs,refs,marks


def trial(run,c,meta,levels_,xs,refs,handle,stream,smoke):
    native=meta["native"]
    target=Trial(c,(dict(x=xs[native]),refs[native],{}),handle,stream)
    init=target.start(run)
    run.write("capture",params=c,initial=init,levels=levels_)
    assert init["status"]=="ready"
    validate(c,init["nodes"])
    buf=target.inputs["x"]
    addresses=[v.data_ptr() for v in (buf,*(t["y"] for t in target.outputs.values()),*target.work.values())]
    assert len(set(addresses))==len(addresses)

    def set_input(p):
        buf.copy_(xs[p])
        target.original["x"]=xs[p]

    ready=[]
    saved={}
    for p in run.order(levels_):
        set_input(p)
        sample={}
        for a in run.order(ARMS):
            target.outputs[a]["y"].fill_(torch.nan)
            target.direct[a]()
            sample[a]=target.outputs[a]["y"].clone()
        quality={a:result(c,dict(y=v),refs[p],{}) for a,v in sample.items()}
        copy=torch.equal(sample["old"],sample["aa"])
        target.poison()
        for a in run.order(ARMS):
            target.warm[a]()
        intact=target.integrity()
        replay=all(torch.equal(target.outputs[a]["y"],y) for a,y in sample.items())
        hashes={a:signature([t]) for a,t in sample.items()}
        passed=copy and replay and all(intact.values()) and all(t["valid"] for t in quality.values())
        run.write("check",penalty=p,valid=passed,quality=quality,duplicate=copy,
                  replay=replay,hashes=hashes,**intact)
        assert all(intact.values())
        if passed:
            ready.append(p)
            saved[p]=sample
    for phase in run.order(PHASES):
        if not smoke and ready:
            timing(run,target.warm,ready,set_input,31,phase,PHASES[phase])
        for p in run.order(ready):
            set_input(p)
            target.poison()
            for a in run.order(ARMS):
                target.warm[a]()
            target.answers={a:dict(y=t) for a,t in saved[p].items()}
            assert all(target.valid().values())
        run.write("after",phase=phase,verified=sorted(ready),stable_address=addresses==[
            v.data_ptr() for v in (buf,*(t["y"] for t in target.outputs.values()),*target.work.values())])


def setting(run,model,r,net,x,dt,handle,stream,smoke):
    run.tags=dict(model=model,run=r,dtype=dt)
    begin=sync_time()
    values,details=record(net,x,model)
    run.write("observed",**details)
    count=0
    for t in run.order(sites(model)):
        i=t["site"]
        run.tags.update(site=i)
        penalties=levels(t,CHANGES[0])
        xs,refs,marks=operands(values[i],penalties)
        run.write("operands",marks=marks)
        assert marks[t["native"]]["x"]==details["tensors"][i]["operand"]
        for pr in run.order(CHANGES):
            run.tags["pr"]=pr
            trial(run,config(dict(t,op="softmax"),pr,dt,1),t,levels(t,pr),xs,refs,handle,stream,smoke)
            run.tags.pop("pr")
            count+=len(levels(t,pr))
        run.tags.pop("site")
        del xs,refs
    run.write("finished",cells=count,seconds=sync_time()-begin,hw=telemetry())
    print(model,r,dt,count,"checks in",round(sync_time()-begin,2),"seconds",flush=True)


@torch.no_grad()
def main(model,r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    path=out/f"{model}-{r}.jsonl.gz"
    net=pretrained(model)
    ids=images(r,False)
    cfg,(picture,)=load_images(net,[ids],imagesize(model))
    del net
    with session(path,seed(model,r,False),[str(HERE/f) for f in SOURCE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,v):
            run.write("model",model=model,run=r,smoke=smoke,cudnn=v,corpus=CORPUS_HASH,
                      ids=ids,timm=version("timm"),config=cfg,weights=weights(model),libraries=manifest())
            for dt in run.order(TYPES):
                net=pretrained(model).to(device="cuda",dtype=KIND[dt]).eval()
                x=picture.to(device="cuda",dtype=KIND[dt])
                setting(run,model,r,net,x,dt,handle,stream,smoke)
                del net
        run.tags={}
        run.write("complete",hw=telemetry())


def arguments(default):
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=default)
    return cli.parse_args()


if __name__=="__main__":
    a=arguments(ROOT)
    main(a.model,a.run,a.smoke,a.out)
