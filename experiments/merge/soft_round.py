"""Probe only the division numerator, holding masks, inputs and executable graphs fixed."""
from argparse import ArgumentParser
from functools import partial
from importlib.metadata import version
import math
from pathlib import Path
import torch

from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_design import weights
from .build import HERE,RESULTS
from .burst import capture
from .framework import FW,bind,dnn,manifest,submit
from .framework_data import guard,result
from .fw_variant_load import library
from .lm_inputs import signature
from .shift import SOURCE as BASE_FILES,timing
from .shift_observe import record,apply
from .site_assets import images as load_images
from .soft_round_build import manifest as changes
from .soft_round_design import (MODEL,SITE,SOURCE,SCORE,LEVELS,ARMS,HISTORY,TYPES,PRS,PHASES,
                                commands,entry,images,seed,verify_nodes)
from .vision_ops import imagesize,pretrained
from .vtrace_call import gold
from .vtrace_design import config

ROOT=RESULTS/"soft_round"
FILES=BASE_FILES+("SOFT_ROUND.md","soft_round_design.py","soft_round_build.py","soft_round.py",
                  "fw_variant.py","fw_variant_load.py","burst.py","shift_protocol.sha256")


def scores(data):
    matrices={}
    refs={}
    projected={}
    details={}
    for p,v in SCORE.items():
        z=torch.zeros_like(data[0]) if v is None else apply(*data,v).contiguous()
        y=gold("softmax",{"x":z})[0]
        matrices[p],refs[p]=z,y
        d=z.double()
        small=projected[p]=(d-d.amax(1,keepdim=True))<(-35*math.log(2))
        assert bool((y["y"][small]==0).all())
        details[p]=dict(input=signature([z]),gold=signature([y["y"]]),tiny=int(small.sum()),
                        mask=signature([small]),size=d.numel())
    return matrices,refs,projected,details


def trial(run,pr,bank,refs,mask,handle,stream,smoke):
    begin=sync_time()
    c=config(dict(entry(),op="softmax"),pr,"f16",1)
    ref=refs["native"]
    guards=[]
    x=guard(bank["native"],guards).copy_(bank["native"])
    out,work,direct=bind(c,dict(x=x),ref,guards,stream,handle)
    values=dict(LEVELS,mark=1.)
    scalar={k:torch.tensor([v],dtype=torch.float32,device="cuda") for k,v in values.items()}
    assert all(float(scalar[k].cpu().item())==v for k,v in values.items())
    control=guard(scalar["keep"],guards).copy_(scalar["keep"])
    for kind in TYPES:
        out[kind]=dict(y=guard(ref["y"],guards))
        args=FW(stream=stream,handle=handle,x=x.data_ptr(),y=out[kind]["y"].data_ptr(),type=1,
                workspace=control.data_ptr(),workspace_bytes=4,m=c["m"],n=c["n"],groups=1,inner=1,k=c["k"])
        direct[kind]=partial(submit,library(kind,pr,"new").fw_launch,args)
    graphs={}
    nodes={}
    for a in run.order(ARMS):
        direct[a]()
        graphs[a],nodes[a]=capture(direct[a],1)
    verify_nodes(pr,nodes)
    run.write("setup",nodes=nodes,params=c,levels=LEVELS,elapsed=sync_time()-begin)

    def put(p,k):
        x.copy_(bank[p])
        control.copy_(scalar[k])

    def intact():
        return all(bool((torch.cat([a for a in guards if a.dtype==dt])==25).all())
                   for dt in {a.dtype for a in guards})

    answers={}
    ready=[]
    for p in run.order(SOURCE):
        put(p,"keep")
        keep=answers[p]={}
        checked={}
        valid=True
        for a in run.order(ARMS):
            y=out[a]["y"]
            y.fill_(torch.nan)
            direct[a]()
            keep[a]=y.clone()
            checked[a]=result(c,out[a],refs[p],{})
            valid=valid and checked[a]["valid"]
            y.fill_(torch.nan)
            graphs[a]()
            assert torch.equal(y,keep[a])
        assert torch.equal(keep["aa"],keep["old"])
        same=torch.equal(keep["rounddiv"],keep["new"])
        stable={}
        probes={}
        for a in TYPES:
            y=out[a]["y"]
            matches=True
            for k in run.order(LEVELS):
                put(p,k)
                y.fill_(torch.nan)
                graphs[a]()
                matches=torch.equal(y,keep[a]) and matches
                assert torch.equal(x,bank[p]) and torch.equal(control,scalar[k])
            stable[a]=matches
            put(p,"mark")
            y.fill_(torch.nan)
            graphs[a]()
            changed=y.ne(keep[a])
            assert bool(torch.isfinite(y).all()) and bool((keep[a][changed]==0).all())
            probes[a]=dict(count=int(changed.sum()),mask=signature([changed]),disagree=int((changed!=mask[p]).sum()))
        assert intact()
        assert probes[TYPES[0]]==probes[TYPES[1]]
        if p=="flat":
            assert probes[TYPES[0]]["count"]==0
        if p=="native":
            assert probes[TYPES[0]]["count"]>0
        passed=bool(valid and same and all(stable.values()))
        run.write("quality",score=p,passed=passed,checks=checked,exact=same,stable=stable,
                  outputs={a:signature([y]) for a,y in keep.items()},mark=probes,
                  reciprocal_diff=int(keep["roundmul"].ne(keep["new"]).sum()))
        if passed:
            ready.append(p)
    schedule={name:q for name,q in commands().items() if q[0] in ready}
    addresses=[v.data_ptr() for v in (x,control,*[out[a]["y"] for a in ARMS])]
    assert len(set(addresses))==len(addresses)

    def choose(name):
        nonlocal selected
        p,a,k=schedule[name]
        put(p,k)
        selected=graphs[a]

    def replay():
        selected()

    selected=None
    for phase in run.order(PHASES):
        if not smoke and schedule:
            timing(run,{"graph":replay},schedule,choose,31,phase,PHASES[phase])
        for name in run.order(schedule):
            p,a,k=schedule[name]
            choose(name)
            y=out[a]["y"]
            y.fill_(torch.nan)
            replay()
            assert torch.equal(y,answers[p][a]) and torch.equal(x,bank[p]) and torch.equal(control,scalar[k])
        assert intact() and addresses==[v.data_ptr() for v in (x,control,*[out[a]["y"] for a in ARMS])]
        run.write("after",phase=phase,safe=True,verified=len(schedule))
    run.write("finish",verified=sorted(ready),elapsed=sync_time()-begin)
    print(pr,"passed",sorted(ready),round(sync_time()-begin,1),flush=True)


@torch.no_grad()
def main(r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    ids=images(r)
    net=pretrained(MODEL)
    cfg,(picture,)=load_images(net,[ids],imagesize(MODEL))
    with session(out/f"{MODEL}-{r}.jsonl.gz",seed(r),[str(HERE/f) for f in FILES]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,v):
            run.write("model",model=MODEL,run=r,ids=ids,smoke=smoke,corpus=CORPUS_HASH,
                      config=cfg,weights=weights(MODEL),timm=version("timm"),cudnn=v,
                      libraries=manifest(),controls=changes(on_device=True))
            data,details=record(net.half().cuda().eval(),picture.to(device="cuda",dtype=torch.float16),MODEL)
            bank,refs,mask,desc=scores(data[SITE])
            assert desc["native"]["input"]==details["tensors"][SITE]["operand"]
            run.write("observed",description=desc,**details)
            for pr in run.order(PRS):
                run.tags=dict(run=r,pr=pr)
                trial(run,pr,bank,refs,mask,handle,stream,smoke)
            run.tags={}
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.run,a.smoke,a.out)
