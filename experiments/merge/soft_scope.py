"""Transfer two local source interventions to the native Swin graphs."""
from collections import Counter
from functools import partial
from importlib.metadata import version
import torch
from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_design import weights
from .build import HERE,RESULTS
from .framework import FW,bind,binary,dnn,manifest,submit
from .framework_data import guard,result
from .fw_variant_load import library
from .lm_inputs import signature
from .shift import arguments,timing
from .shift_design import census
from .shift_full import FILES as PARENT,capture,describe,intact,replace
from .shift_observe import apply,record
from .site_assets import images as load_images
from .soft_scope_build import manifest as controls
from .soft_scope_design import (ARMS,FRIEND,PR,PHASES,REPS,TARGETS,CONTROL,PATCHES,images,
                                 seed,sites,validate)
from .vision_ops import imagesize,pretrained
from .vtrace_call import gold,key
from .vtrace_design import config

ROOT=RESULTS/"soft_scope"
FILES=PARENT+("SOFT_SCOPE.md","soft_scope_build.py","soft_scope.py","soft_scope_design.py",
              "soft_pad_build.py","soft_round_build.py","fw_variant.py","fw_variant_load.py",
              "soft_pad_protocol.sha256","shift_full_protocol.sha256")


def equivalent(d):
    return {k:torch.equal(d[k],d[v]) for k,v in {**CONTROL,**FRIEND}.items()}


def one(run,t,original,stream,handle,smoke):
    c=config(dict(t,op="softmax"),PR,"f16",1)
    y=apply(*original,t["native"]).contiguous()
    expected,_=gold("softmax",dict(x=y))
    sentinels=[]
    x=guard(y,sentinels).copy_(y)
    out,work,direct=bind(c,dict(x=x),expected,sentinels,stream,handle)
    for a in ("bb",*PATCHES):
        dst=guard(x,sentinels)
        out[a]=dict(y=dst)
        args=FW.from_buffer_copy(direct["new"].args[1])
        args.y=dst.data_ptr()
        # These warp softmax specializations use no scratch.
        fn=binary(PR,"new") if a=="bb" else library(a,PR,"new").fw_launch
        direct[a]=partial(submit,fn,args)
    assert len({direct[a].args[1].x for a in ARMS})==1
    assert len({direct[a].args[1].y for a in ARMS})==len(ARMS)
    graphs,trace,kept,quality={},{},{},{}
    for a in run.order(ARMS):
        z=out[a]["y"]
        z.fill_(torch.nan)
        direct[a]()
        kept[a]=z.clone()
        quality[a]=result(c,out[a],expected,{})
        z.fill_(torch.nan)
        graphs[a],_,trace[a]=capture(direct[a])
        assert torch.equal(z,kept[a])
    assert c==validate(t,trace)
    state=dict(config=c,pads=sentinels,out=out,work=work,direct=direct,trace=trace,x=x)
    same=equivalent(kept)
    assert same["old"] and same["new"] and intact({0:state}) and torch.equal(x,y)
    run.write("site",config=c,nodes=trace,same=same,quality=quality,input_hash=signature([y]),
              outputs={a:signature([v]) for a,v in kept.items()})
    for phase in run.order(PHASES):
        if not smoke:
            timing(run,graphs,("local",),lambda _:None,31,phase,PHASES[phase])
        for a in run.order(ARMS):
            out[a]["y"].fill_(torch.nan)
            graphs[a]()
            assert torch.equal(out[a]["y"],kept[a]) and torch.equal(x,y)
        assert intact({0:state})
        run.write("local",phase=phase,verified=True)
    return state


def network(run,net,pictures,rows,banks,replay,smoke):
    x=pictures[0].clone()
    graphs,outputs={},{}
    common=None
    for a in run.order(ARMS):
        with replace(net,rows,banks[a],"new"):
            ref=net(x)
        with replace(net,rows,banks[a],"new"):
            graphs[a],outputs[a],trace=capture(lambda:net(x))
        assert torch.equal(outputs[a],ref)
        actual=key(trace)
        expected=Counter()
        for t in rows:
            expected.update(key(replay[t["site"]]["trace"][a]))
        assert not expected-actual
        outside=actual-expected
        if common is None:
            common=outside
        assert outside==common
        run.write("network",arm=a,nodes=len(trace),observed=sorted(actual.items()),
                  inside=sorted(expected.items()),outside=sum(outside.values()))
    for j in run.order(range(1 if smoke else REPS)):
        run.tags["request"]=j
        x.copy_(pictures[j])
        native=net(x)
        assert bool(torch.isfinite(native).all())
        kept,check={},{}
        for a in run.order(ARMS):
            with replace(net,rows,banks[a],"new",verify=True) as records:
                y=kept[a]=net(x)
            outputs[a].fill_(torch.nan)
            graphs[a]()
            assert torch.equal(outputs[a],y)
            test=[(i,t["checks"]["y"]) for i,_,t in records]
            check[a]=dict(count=len(test),failure=[i for i,v in test if not v["ok"]],
                          distribution=[i for i,v in test if not v["distribution"]])
        equal=equivalent(kept)
        assert equal["old"] and equal["new"] and intact(replay)
        run.write("check",calls=check,same=equal,image=signature([x]),
                  hashes={a:signature([v]) for a,v in dict(kept,stock=native).items()},
                  stock={a:describe(v,native) for a,v in kept.items()},
                  comparisons={b:{a:describe(v,kept[b]) for a,v in kept.items()} for b in TARGETS})
        if not smoke:
            timing(run,graphs,("full",),lambda _:None,21,"full",None)
        for a in run.order(ARMS):
            outputs[a].fill_(torch.nan)
            graphs[a]()
            assert torch.equal(outputs[a],kept[a])
        assert intact(replay) and torch.equal(x,pictures[j])
        run.write("after",verified=True)
        run.tags.pop("request")


@torch.no_grad()
def main(model,r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    ids=images(r)
    net=pretrained(model)
    cfg,arr=load_images(net,[[k] for k in ids],imagesize(model))
    with session(out/f"{model}-{r}.jsonl.gz",seed(model,r),[str(HERE/v) for v in FILES]) as run:
        start=sync_time()
        net=net.half().cuda().eval()
        rows=sites(model)
        assert census(model,net)==rows
        stream=torch.cuda.current_stream().cuda_stream
        pictures=[x.to(device="cuda",dtype=torch.float16) for x in arr]
        with dnn(stream) as (handle,v):
            run.write("model",model=model,run=r,smoke=smoke,cudnn=v,corpus=CORPUS_HASH,ids=ids,
                      timm=version("timm"),config=cfg,weights=weights(model),libraries=manifest(),
                      patches=controls(on_device=True))
            data,info=record(net,pictures[0],model)
            run.write("observed",**info)
            state={}
            run.tags=dict(run=r,model=model)
            for t in run.order(rows):
                j=t["site"]
                run.tags["site"]=j
                state[j]=one(run,t,data[j],stream,handle,smoke)
                run.tags.pop("site")
            # Reuse the fixed site collector. Each view maps the captured
            # slot to the designated implementation at every position.
            banks={a:{i:dict(config=d["config"],direct={"new":d["direct"][a]},out={"new":d["out"][a]})
                      for i,d in state.items()} for a in ARMS}
            network(run,net,pictures[1:],rows,banks,state,smoke)
        run.tags={}
        elapsed=sync_time()-start
        run.write("complete",hw=telemetry(),seconds=elapsed,peak=torch.cuda.max_memory_allocated())
        print(model,r,"sites",len(rows),"requests",1 if smoke else REPS,"seconds",round(elapsed,2),flush=True)


if __name__=="__main__":
    a=arguments(ROOT)
    main(a.model,a.run,a.smoke,a.out)
