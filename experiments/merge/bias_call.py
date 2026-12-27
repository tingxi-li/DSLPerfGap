"""Match single-axis PyTorch indexing to the two original int64 Gather paths."""
from functools import partial

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .bias_build import load
from .bias_design import CACHED,sites
from .framework import FW,submit
from .lm_inputs import signature
from .vision_ops import dims


def launch(x,z,y,call,tag):
    assert tag in ("old","aa","new","grid")
    m,n,k,w=(call[t] for t in ("m","n","k","inner"))
    assert x.numel()==m*n*w and y.numel()==m*k*w and z.numel()==k
    assert x.dtype==y.dtype and x.dtype in (torch.float32,torch.float16) and z.dtype==torch.int64
    assert all(t.is_contiguous() and t.is_cuda and t.data_ptr()%16==0 for t in (x,z,y))
    assert call["axis"] in (0,1) and (m==1 or call["axis"]==1)
    kind="control" if tag=="grid" else "landed" if tag=="new" else "parent"
    params=FW(stream=torch.cuda.current_stream().cuda_stream,x=x.data_ptr(),ids=z.data_ptr(),y=y.data_ptr(),
              m=m,n=n,inner=w,groups=1,k=k,type=int(x.dtype==torch.float16),
              flags=int(tag=="grid"),mode=int(call["axis"]==0))
    return partial(submit,load(kind),params)


def reset(net,key):
    if key in CACHED:
        count=0
        for m in net.modules():
            if hasattr(m,"attention_bias_cache"):
                m.attention_bias_cache.clear()
                count+=1
        assert count==len(sites(key))


def describe(args):
    x,multi=args[:2]
    (axis,z),=[(i,t) for i,t in enumerate(multi) if t is not None]
    assert x.is_contiguous() and z.is_contiguous() and z.dtype==torch.int64
    return x,z,axis


class Monitor(TorchDispatchMode):
    """No GPU-to-host reads or synchronization inside the captured calls."""
    def __init__(self,key,plan=None,observe=False):
        super().__init__()
        self.frame=sites(key)
        self.pos=0
        self.plan=plan
        self.observe=observe
        self.actual=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if func!=torch.ops.aten.index.Tensor:
            return func(*args,**(kwargs or {}))
        x,z,i=describe(args)
        c=self.frame[self.pos]
        assert (dims(x),dims(z),i)==(c["shape"],c["index"],c["axis"])
        if self.plan is None:
            y=func(*args,**(kwargs or {}))
        else:
            assert not kwargs
            shape=tuple(x.shape[:i])+tuple(z.shape)+tuple(x.shape[i+1:])
            y=torch.empty(shape,dtype=x.dtype,device=x.device)
            launch(x,z,y,c,self.plan[self.pos])()
        if self.observe:
            self.actual.append((x.clone(),z.clone(),y.clone()))
        assert dims(y)==c["output"] and y.is_contiguous()
        self.pos+=1
        return y


def observe(net,x,key,first=False,verify_warm=False):
    if not first:
        reset(net,key)
    with Monitor(key,observe=True) as calls:
        ref=net(x)
    assert calls.pos==len(sites(key))
    assert ref.shape==(x.shape[0],1000) and bool(torch.isfinite(ref).all())
    hashes=[]
    for c,(table,idx,gold) in zip(sites(key),calls.actual,strict=True):
        assert bool(((idx>=0)&(idx<c["n"])).all()) and bool(torch.isfinite(table).all())
        y=table.index_select(c["axis"],idx.reshape(-1)).view(gold.shape)
        assert torch.equal(y,gold)
        hashes.append(dict(table=signature([table]),ids=signature([idx]),target=signature([gold])))
    warm=None
    if verify_warm:
        with Monitor(key) as regular:
            second=net(x)
        assert torch.equal(ref,second)
        warm=regular.pos
        assert warm==(0 if key in CACHED else calls.pos)
    return ref,calls.actual,hashes,warm


def forward(net,x,key,mapping):
    reset(net,key)
    if mapping is None:
        return net(x)
    with Monitor(key,plan=mapping) as m:
        y=net(x)
    assert m.pos==len(mapping)==len(m.frame)
    return y
