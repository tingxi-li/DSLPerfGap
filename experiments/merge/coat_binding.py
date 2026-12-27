"""Route only CoaT key normalization through the two historical CUDA bindings."""
from collections import Counter
from functools import partial

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.pilot.common import sync_time
from .coat_design import KERNEL, P, assign
from .driver_graph import launches
from .framework import FW, bind, submit
from .framework_data import guard, result
from .fw_dispatch_build import VARIANT
from .fw_variant_load import library


def pack(x,g):
    b,h,n,d=x.shape
    assert 0<g<=h and h%g==0
    z=x.reshape(b,h//g,g,n,d).transpose(2,3)
    return z.contiguous().view(b*h//g,n,g*d)


def unpack(y,h,g):
    m,n,d=y.shape
    b=m*g//h
    return y.view(b,h//g,n,g,d//g).transpose(2,3).contiguous().view(b,h,n,d//g)


def args_for(x,t):
    b,h,n,d=x.shape
    assert (h,n,d)==(t["heads"],t["n"],t["d"])
    assert x.stride()[1:]==(d,3*h*d,1) and not x.is_contiguous()
    return b,h,n,d


def verify_call(state,x,output):
    want=torch.softmax(x,dim=1,dtype=torch.float64).to(x.dtype)
    return result(state["cfg"],dict(y=output),dict(y=want),{})


def capture(fn):
    sync_time()
    graph=torch.cuda.CUDAGraph(keep_graph=True)
    graph.capture_begin()
    value=fn()
    graph.capture_end()
    graph.instantiate()
    graph.replay()
    return graph.replay,value,launches(graph)


def encoded(nodes):
    def key(x):
        if x["kind"]:
            return x["kind"],
        assert x["status"]==0 and x["kernel"]
        return 0,x["kernel"],tuple(x["grid"]),tuple(x["block"]),x["shared"]
    return Counter(map(key,nodes))


def prepare(t,cfg,x,stream,handle):
    args_for(x,t)
    pads=[]
    a=pack(x,cfg["g"])
    assert a.shape==(cfg["m"],cfg["n"],cfg["inner"])
    assert torch.equal(x,unpack(a,t["heads"],cfg["g"]))
    held=guard(a,pads).copy_(a)
    outputs,tmp,fns=bind(cfg,dict(x=held),dict(y=held),pads,stream,handle)
    dll=library(VARIANT,P,"new")
    for side in ("twin","x4"):
        params=FW.from_buffer_copy(fns["new"].args[1])
        params.flags=0 if side=="twin" else 4+1024*cfg["by"]
        fns[side]=partial(submit,dll.fw_launch,params)
        outputs[side]=outputs["new"]
    assert set(fns)==set(KERNEL)
    return dict(t=t,cfg=cfg,pads=pads,incoming=x,held=held,outputs=outputs,tmp=tmp,fns=fns,trace={})


def intact(states):
    pads=[p for z in states for p in z["pads"]]
    return all(bool((torch.cat([p for p in pads if p.dtype==dtype])==25).all()) for dtype in
               sorted({p.dtype for p in pads},key=str))


def invoke(z,side,x):
    fn=z["fns"][side]
    assert x.is_contiguous() and x.data_ptr()%16==0 and x.shape==z["held"].shape
    fn.args[1].x=x.data_ptr()
    fn()
    return z["outputs"][side]["y"]


def apply(z,side,x,checks=None):
    args_for(x,z["t"])
    g=z["cfg"]["g"]
    source=pack(x,g)
    if checks is not None:
        copy=source.clone()
        z["outputs"][side]["y"].fill_(torch.nan)
    y=invoke(z,side,source)
    out=unpack(y,x.shape[1],g)
    if checks is not None:
        quality=verify_call(z,copy,y)
        assert torch.equal(copy,source) and torch.equal(pack(out,g),y)
        checks.append(quality)
    return out


class Forward(TorchDispatchMode):
    """A visible softmax in the original forward is the sole substitution boundary."""
    def __init__(self,sites,states=None,arm=None,checks=None):
        super().__init__()
        self.sites=sites
        self.states=states
        self.arm=arm
        self.checks=checks
        self.pos=0
        self.keys=[]
        self.stack=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if func!=torch.ops.aten._softmax.default:
            return func(*args,**(kwargs or {}))
        x,dim,half=args
        assert dim==2 and not half
        i=self.pos
        self.pos+=1
        t=self.sites[i]
        assert t["site"]==i
        args_for(x,t)
        if self.states is None:
            assert self.stack[-1]==t["source"]
            self.keys.append(x)
            out=func(*args,**(kwargs or {}))
            assert out.is_contiguous() and out.dtype==x.dtype
            return out
        z=self.states[i]
        out=apply(z,assign(self.arm,i),x,self.checks)
        assert out.is_contiguous() and out.shape==x.shape and out.dtype==x.dtype
        return out

    def run(self,net,x):
        assert self.pos==0
        with self:
            logits=net(x)
        assert self.pos==len(self.sites)
        return logits


def observe(net,x,sites):
    mode=Forward(sites)
    def enter(name):
        def fn(*_a):
            mode.stack.append(name)
        return fn
    def leave(name):
        def fn(*_a):
            assert mode.stack.pop()==name
        return fn
    hooks=[]
    for q in sites:
        name=q["source"]
        part=net.get_submodule(name)
        hooks.extend([part.register_forward_pre_hook(enter(name)),part.register_forward_hook(leave(name))])
    try:
        y=mode.run(net,x)
    finally:
        for h in hooks:
            h.remove()
    assert not mode.stack and len(mode.keys)==len(sites)
    assert torch.equal(y,net(x))
    return mode.keys
