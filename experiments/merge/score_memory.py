"""K3c. Reuse only the final, disjoint K/V destinations across serial calls."""
from contextlib import contextmanager
import gc
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicLayer

from . import score_path
from .score_path_design import FULL


def affected(q):
    return q["model"]=="q3" and q["dtype"]=="fp32" and q["prefix"]>=8000


def append(layer,k,v,out):
    layer.keys=torch.cat([layer.keys,k],dim=-2,out=out[0])
    layer.values=torch.cat([layer.values,v],dim=-2,out=out[1])
    return layer.keys,layer.values


@contextmanager
def destinations(q):
    if not affected(q):
        yield
        return
    # Keep all direct outputs and all private graph pools separate. Every
    # timed graph still contains both complete concatenations at every layer.
    original=DynamicLayer.update
    capture=score_path.capture
    count=q["layers"]
    shape=(1,q["kv"],q["n"],q["width"])
    sinks=[]
    audited=[]

    def release(fn,arm,stage):
        # All work here is outside timed replay. Keep live outputs, KV sinks
        # and timed graphs. Drop dead references and return idle segments.
        if fn.func.__self__.legacy[0][0].is_cuda:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            print("KV",q["n"],q["q"],arm,stage,torch.cuda.memory_allocated(),
                  torch.cuda.memory_reserved(),torch.cuda.mem_get_info()[0],flush=True)

    def controlled(fn):
        if fn.func.__name__!="full":
            return capture(fn)
        arm,=fn.args
        assert fn.func.__self__.q==q and arm in FULL and arm not in audited
        # DynamicCache.from_legacy_cache also invokes update() once per
        # layer. That call is a pointer binding, not a concatenation.
        release(fn,arm,"begin")
        saved=[]
        native_prefix=[]
        def bind(log,layer,k,v,*args,**kwargs):
            index=len(log)%count
            src=fn.func.__self__.legacy[index]
            assert layer.keys is None and layer.values is None
            assert k is src[0] and v is src[1] and k.size(-2)==v.size(-2)==q["prefix"]
            pair=original(layer,k,v,*args,**kwargs)
            assert pair[0] is k and pair[1] is v
            log.append(index)
            return pair
        def track(layer,k,v,*args,**kwargs):
            if layer.keys is None:
                return bind(native_prefix,layer,k,v,*args,**kwargs)
            pair=original(layer,k,v,*args,**kwargs)
            if torch.cuda.is_current_stream_capturing():
                saved.append(pair)
            return pair
        with patch.object(DynamicLayer,"update",track):
            old_replay,expected,native=capture(fn)
        assert len(saved)==count and native_prefix==list(range(count))*3
        if expected.is_cuda:
            torch.cuda.synchronize()
        del old_replay
        release(fn,arm,"reference")
        if not sinks:
            sinks.extend(tuple(torch.empty_like(x) for x in pair) for pair in saved)
        assert len({x.data_ptr() for pair in sinks for x in pair})==2*count
        for a,b in zip(saved,sinks,strict=True):
            for x,y in zip(a,b,strict=True):
                assert x.shape==y.shape==shape and x.stride()==y.stride()
                assert x.dtype==y.dtype==torch.float32 and x.data_ptr()!=y.data_ptr()
        calls=[]
        prefixes=[]
        def update(layer,k,v,*args,**kwargs):
            if layer.keys is None:
                return bind(prefixes,layer,k,v,*args,**kwargs)
            i=len(calls)%count
            calls.append(i)
            assert layer.keys.shape[-2]==layer.values.shape[-2]==q["prefix"]
            assert k.shape[-2]==v.shape[-2]==q["q"]
            return append(layer,k,v,sinks[i])
        with patch.object(DynamicLayer,"update",update):
            replay,y,meta=capture(fn)
        assert calls==prefixes==native_prefix
        assert native==meta,(arm,native,meta)
        # Poison the explicit destinations after the warm-up replays. Compare
        # every element from a fresh replay to the untouched graph.
        for pair in sinks:
            for x in pair:
                x.fill_(torch.nan)
        y.fill_(torch.nan)
        replay()
        assert torch.equal(y,expected)
        assert all(torch.equal(x,y) for a,b in zip(saved,sinks,strict=True) for x,y in zip(a,b,strict=True))
        meta["cache_audit"]=dict(bindings=count,concats=2*count,elements=2*count*q["kv"]*q["n"]*q["width"],
                                 kv=True,logits=True,launches=True)
        audited.append(arm)
        saved.clear()
        del expected,a,b,x
        return replay,y,meta

    with patch.object(score_path,"capture",controlled):
        yield
    assert sorted(audited)==sorted(FULL)
