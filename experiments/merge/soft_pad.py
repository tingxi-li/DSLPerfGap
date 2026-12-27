"""Two control values in one graph, split at the actual row width of Swin site 454."""
from argparse import ArgumentParser
from functools import partial
from importlib.metadata import version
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
from .shift import timing
from .shift_observe import record
from .site_assets import images as load_images
from .soft_round import scores,FILES as PARENT
from .soft_pad_build import manifest as additions
from .soft_pad_design import (SOURCE,SITE,MODEL,PRS,CONTROLS,MARKS,TYPES,EARLY,EXTRA,PHASES,
                              commands,entry,images,seed,verify_nodes,arms)
from .vision_ops import imagesize,pretrained
from .vtrace_design import config

ROOT=RESULTS/"soft_pad"
FILES=PARENT+("SOFT_PAD.md","soft_pad_design.py","soft_pad_build.py","soft_pad.py","soft_round_protocol.sha256")


def trial(run,p,bank,refs,mask,handle,stream,smoke):
    start=sync_time()
    c=config(dict(entry(),op="softmax"),p,"f16",1)
    guards=[]
    tokens={k:torch.tensor(v,dtype=torch.float32,device="cuda") for k,v in {**CONTROLS,**MARKS}.items()}
    assert all(tuple(tokens[k].cpu().tolist())==v for k,v in {**CONTROLS,**MARKS}.items())
    token=guard(tokens["kk"],guards).copy_(tokens["kk"])
    assert all(tuple(z.shape)==(9216,144,1) for z in bank.values())
    wide={s:torch.nn.functional.pad(z,(0,0,0,112),value=-torch.inf) for s,z in bank.items()}
    assert all(tuple(z.shape)==(9216,256,1) and z.is_contiguous() for z in wide.values())
    x=guard(bank["native"],guards).copy_(bank["native"])
    x2=guard(wide["native"],guards).copy_(wide["native"])
    out,work,direct=bind(c,dict(x=x),refs["native"],guards,stream,handle)

    def make(kind,z,y,n):
        args=FW(stream=stream,handle=handle,x=z.data_ptr(),y=y.data_ptr(),type=1,
                workspace=token.data_ptr(),workspace_bytes=12,m=c["m"],n=n,groups=1,inner=1,k=c["k"])
        return partial(submit,library(kind,p,"new").fw_launch,args)

    all_arms=arms(p)
    for a in all_arms:
        if a not in direct:
            out[a]=dict(y=guard(x,guards))
            direct[a]=make(a,x,out[a]["y"],144)
    nodes,graphs,extra,wide_calls,wide_y={},{},{},{},{}
    for a in run.order(all_arms):
        direct[a]()
        graphs[a],nodes[a]=capture(direct[a],1)
        if a in TYPES:
            wide_y[a]=guard(x2,guards)
            fn=make(a,x2,wide_y[a],256)
            fn()
            wide_calls[a],extra[a]=capture(fn,1)
    verify_nodes(p,nodes,extra)
    run.write("setup",nodes=nodes,wide=extra,params=c,controls=CONTROLS,elapsed=sync_time()-start)

    def put(s,k):
        x.copy_(bank[s])
        token.copy_(tokens[k])

    def intact():
        return all(bool((torch.cat([a for a in guards if a.dtype==dt])==25).all())
                   for dt in {a.dtype for a in guards})

    def location(s,a,y):
        v=wide_y[a]
        x2.copy_(wide[s])
        reports={}
        for k in ("kk","left","right"):
            put(s,k)
            v.fill_(torch.nan)
            wide_calls[a]()
            assert torch.equal(x2,wide[s]) and torch.isfinite(v).all()
            if k=="kk":
                original=v.clone()
                assert torch.equal(original[:,:144],y) and bool((original[:,144:]==0).all())
                continue
            inside=v[:,:144].ne(original[:,:144])
            outside=v[:,144:].ne(original[:,144:])
            test=out[a]["y"]
            test.fill_(torch.nan)
            graphs[a]()
            assert torch.equal(test,v[:,:144]) and torch.equal(x,bank[s]) and torch.equal(token,tokens[k])
            assert bool((y[inside]==0).all())
            reports[k]=dict(left=int(inside.sum()),right=int(outside.sum()),
                            diff=int((inside!=mask[s]).sum()),changed=signature([inside]))
        assert reports["right"]["left"]==0 and reports["right"]["right"]==EXTRA
        assert reports["left"]["right"]==0
        return reports

    answers={}
    ready=[]
    for s in run.order(SOURCE):
        put(s,"kk")
        keep=answers[s]={}
        logs={}
        for a in run.order(all_arms):
            y=out[a]["y"]
            y.fill_(torch.nan)
            direct[a]()
            keep[a]=y.clone()
            logs[a]=result(c,out[a],refs[s],{})
            y.fill_(torch.nan)
            graphs[a]()
            assert torch.equal(y,keep[a])
        assert torch.equal(keep["old"],keep["aa"])
        stable={}
        probes={}
        for a in TYPES:
            y=out[a]["y"]
            stable[a]=True
            for k in run.order(CONTROLS):
                put(s,k)
                y.fill_(torch.nan)
                graphs[a]()
                stable[a]=torch.equal(y,keep[a]) and stable[a]
                assert torch.equal(x,bank[s]) and torch.equal(token,tokens[k])
            probes[a]=location(s,a,keep[a])
        assert intact() and probes[TYPES[0]]==probes[TYPES[1]]
        exact=all(torch.equal(keep[a],keep["new"]) for a in ("paddiv",EARLY) if a in keep)
        good=exact and all(stable.values()) and all(t["valid"] and t["checks"]["y"]["distribution"] for t in logs.values())
        run.write("quality",score=s,passed=good,checks=logs,stable=stable,exact=exact,mark=probes,
                  outputs={a:signature([v]) for a,v in keep.items()},
                  reciprocal_diff=int(keep["padmul"].ne(keep["new"]).sum()))
        if good:
            ready.append(s)
    schedule={k:t for k,t in commands(p).items() if t[0] in ready}

    def addresses():
        return [z.data_ptr() for z in (token,x,*[out[a]["y"] for a in all_arms])]
    saved=addresses()
    assert len(saved)==len(set(saved))
    selected=None

    def choose(key):
        nonlocal selected
        s,a,k=schedule[key]
        put(s,k)
        selected=graphs[a]

    def replay():
        selected()

    for phase in run.order(PHASES):
        if not smoke and schedule:
            timing(run,{"graph":replay},schedule,choose,31,phase,PHASES[phase])
        for name in run.order(schedule):
            s,a,k=schedule[name]
            choose(name)
            y=out[a]["y"]
            y.fill_(torch.nan)
            replay()
            assert torch.equal(y,answers[s][a]) and torch.equal(x,bank[s]) and torch.equal(token,tokens[k])
        assert intact() and saved==addresses()
        run.write("after",phase=phase,safe=True,verified=len(schedule))
    run.write("finish",verified=sorted(ready),elapsed=sync_time()-start)
    print(p,"passed",sorted(ready),round(sync_time()-start,1),flush=True)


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
            run.write("model",model=MODEL,run=r,ids=ids,smoke=smoke,corpus=CORPUS_HASH,config=cfg,
                      weights=weights(MODEL),timm=version("timm"),cudnn=v,
                      libraries=manifest(),controls=additions(on_device=True))
            data,details=record(net.half().cuda().eval(),picture.to(device="cuda",dtype=torch.float16),MODEL)
            bank,refs,mask,desc=scores(data[SITE])
            assert desc["native"]["input"]==details["tensors"][SITE]["operand"]
            run.write("observed",description=desc,**details)
            for p in run.order(PRS):
                run.tags=dict(run=r,pr=p)
                trial(run,p,bank,refs,mask,handle,stream,smoke)
            run.tags={}
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    args=cli.parse_args()
    main(args.run,args.smoke,args.out)
