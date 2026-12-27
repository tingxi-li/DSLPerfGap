"""Reissue a real decoder MLP under four combinations of invocation and queue lead."""
from argparse import ArgumentParser
from contextlib import ExitStack,contextmanager
from functools import partial
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import compare,session,sync_time,telemetry
from .bnb_pair import load_both
from .bnb_scope import FILES,System
from .build import HERE
from .clock_design import ARMS,COUNT,SETTINGS,SYSTEMS,TASK,path,work
from .clock_inputs import batch,cells,requests
from .decode_step import Step
from .lm_scope import Prefill
from .mlp_queue_design import DELAY,FOLDER,PRE,names,plan,seed
from .site_assets import language_model,model_info

SOURCES=(*FILES,"MLP_QUEUE.md","clock_design.py","clock_documents.csv","clock_inputs.py",
         "mlp_queue.py","mlp_queue_design.py","mlp_queue_suite.py")


class Layer:
    def __init__(self,sys,x):
        self.sys=sys
        self.i=sys.net.config.num_hidden_layers//2
        self.mlp=sys.net.model.layers[self.i].mlp
        self.x=x.clone(memory_format=torch.preserve_format)
        assert self.x.stride()==x.stride()
        self.names=names(self.i)
        self.modules={k:sys.modules[k] for k in self.names}
        assert list(self.modules.values())==[self.mlp.gate_proj,self.mlp.up_proj,self.mlp.down_proj]

    @contextmanager
    def select(self,a,inputs=None):
        def project(key,x):
            if inputs is not None:
                assert key not in inputs
                inputs[key]=x.clone(memory_format=torch.preserve_format)
            return self.sys.projection(key,"new" if a=="new" else "old",x)
        with ExitStack() as stack:
            for k,m in self.modules.items():
                stack.enter_context(patch.object(m,"forward",partial(project,k)))
            yield

    def forward(self,a,inputs=None):
        with self.select(a,inputs):
            return self.mlp(self.x)

    def validate(self,x,y):
        assert self.x.stride()==x.stride() and self.x.shape==x.shape
        self.x.copy_(x)
        inputs={}
        ref={a:self.forward(a,inputs if a=="old" else None).clone() for a in ARMS}
        assert set(inputs)==set(self.names)
        checks=[]
        for k in self.names:
            z=inputs[k]
            explicit=torch.nn.functional.linear(z,self.sys.reconstruct(k,"old"),self.modules[k].bias)
            old=self.sys.projection(k,"old",z)
            new=self.sys.projection(k,"new",z)
            checks.append(dict(site=k,pair=compare(new,old),old=compare(old,explicit),new=compare(new,explicit)))
        return ref,dict(local=checks,dynamic=compare(ref["old"],y),duplicate=compare(ref["aa"],ref["old"]),
                        pair=compare(ref["new"],ref["old"]))


def activation(sys,step,ids):
    with sys.replaced({}):
        step.update(ids)
    step.poison()
    stack=[]
    def collect(m,x,y):
        stack.append((x[0].clone(memory_format=torch.preserve_format),y.clone()))
    mlp=sys.net.model.layers[sys.net.config.num_hidden_layers//2].mlp
    with mlp.register_forward_hook(collect):
        sys.forward(step,{})
    vals,=stack
    return vals


def timed(fn,events,wait,scratch):
    scratch.fill_(139)
    sync_time()
    start,end=events
    if wait=="lead":
        torch.cuda._sleep(DELAY)
    wall=perf_counter()
    start.record()
    t=perf_counter()
    y=fn()
    submitted=perf_counter()
    end.record()
    pending=not start.query() if wait=="lead" else None
    stop=sync_time()
    return y,dict(wall=(stop-wall)*1e6,submit=(submitted-t)*1e6,
                  event=start.elapsed_time(end)*1e3,pending=pending)


def measure(run,sys,h,inputs):
    p,m,r=[run.tags[k] for k in ("pr","model","run")]
    step=Prefill(sys.net,inputs[0]) if h==128 else Step(sys.net,inputs[0])
    with sys.replaced({}):
        step.update(inputs[0])
    sys.trace(step)
    x,y=activation(sys,step,inputs[0])
    layer=Layer(sys,x)
    run.write("trace",order=sys.order,signatures=sys.signatures,layer=layer.i,mlp=layer.names,
              shape_in=list(x.shape),strides=list(x.stride()))
    graphs=run.capture({a:partial(layer.forward,a) for a in ARMS},"middle")
    def replay(a):
        call,out=graphs[a]
        def fire():
            call()
            return out
        return fire
    calls={a:replay(a) for a in ARMS}
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for ev in events:
        ev.record()
    sync_time()
    for j,(ids,blocks) in enumerate(zip(inputs,plan(p,m,r,h),strict=True)):
        if j:
            x,y=activation(sys,step,ids)
        ref,stats=layer.validate(x,y)
        for a in run.order(ARMS):
            assert torch.equal(calls[a](),ref[a])
        run.write("validation",request=j,**stats)
        fn=partial(layer.mlp,layer.x)
        for i,order in enumerate(blocks):
            samples=[]
            for delay,entry,a in order:
                if entry=="eager":
                    with layer.select(a):
                        out,s=timed(fn,events,delay,run.scratch)
                else:
                    out,s=timed(calls[a],events,delay,run.scratch)
                s["exact"]=torch.equal(out,ref[a])
                samples.append(s)
            run.write("block",request=j,block=i,order=order,samples=samples,hw=telemetry())
        assert torch.equal(layer.x,x)
    run.write("complete",peak_bytes=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(p,m,r,folder):
    assert (p,m) in SETTINGS
    with session(path(folder,p,m,r),seed(p,m,r),[str(HERE/f) for f in SOURCES]) as run:
        libs,metadata=load_both(p)
        net=language_model(m,torch.float16).cuda()
        buf=requests(m,r)
        run.tags=dict(pr=p,model=m,run=r)
        run.write("configuration",libraries=metadata,weights=model_info(m),ids=cells(r),
                  task=TASK,archive=HASHES["data.zip"],cycles=DELAY,smoke=(r==3))
        sys=System(net,libs,p)
        run.write("packed",n=len(sys.modules),equal=True)
        for h in work(p,m,r):
            print("start",p,m,r,h,flush=True)
            torch.cuda.reset_peak_memory_stats()
            run.tags["shape"]=h
            measure(run,sys,h,batch(buf,h))
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",type=int,required=True,choices=SYSTEMS)
    parser.add_argument("--model",required=True,choices=COUNT)
    parser.add_argument("--run",type=int,required=True,choices=range(4))
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    main(a.pr,a.model,a.run,a.out or (PRE if a.run==3 else FOLDER))
