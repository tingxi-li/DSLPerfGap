"""Pair original Paddle code and the Transformers consumer without changing the rest of a model."""
from types import FunctionType
from unittest.mock import patch

import torch
from transformers import DynamicCache,TopKLogitsWarper,masking_utils
from .framework import FW,binary,capacity,submit
from .framework_data import guard
from .lm_inputs import signature
from .score_path_call import MaskTorch,cache_hash
from .warper_design import names


def equal_cache(lhs,rhs):
    return bool(len(lhs)==len(rhs) and all(torch.equal(x,y) for u,v in zip(lhs,rhs) for x,y in zip(u,v)))


def scores(net,ids,past,mask_patch=True):
    cache=DynamicCache.from_legacy_cache(past) if past else None
    kwargs=dict(input_ids=ids[:,-1:].contiguous() if past else ids,past_key_values=cache,
                logits_to_keep=1,use_cache=True)
    if mask_patch:
        with patch.object(masking_utils,"torch",MaskTorch()):
            logits=net(**kwargs).logits
    else:
        logits=net(**kwargs).logits
    assert logits.shape[:2]==(ids.shape[0],1)
    return logits[:,-1,:].contiguous().float()


class Inputs:
    """The cache is from the first 511 observed tokens. The last is teacher-forced."""
    def __init__(self,net,c,batches):
        self.net=net
        self.records={}
        self.c=c
        for j,batch in batches.items():
            ids=torch.tensor(batch[:c["batch"]],dtype=torch.long,device="cuda")
            prefix=c["prefix"]
            if prefix:
                obj=net(input_ids=ids[:,:prefix],logits_to_keep=1,use_cache=True)
                past=obj.past_key_values.to_legacy_cache()
                assert len(past)==net.config.num_hidden_layers
                assert all(y.shape[-2]==prefix for pair in past for y in pair)
                del obj
            else:
                past=()
            ref=scores(net,ids,past,False)
            assert ref.shape==(c["batch"],c["vocab"]) and bool(ref.isfinite().all())
            self.records[j]=(ids,past,ref)
        ids,past,ref=next(iter(self.records.values()))
        self.ids=torch.empty_like(ids)
        self.past=tuple(tuple(torch.empty_like(t) for t in pair) for pair in past)
        self.local=torch.empty_like(ref)
        self.assign(next(iter(self.records)))
        assert torch.equal(self.full(),ref)

    def assign(self,j):
        ids,past,ref=self.records[j]
        self.ids.copy_(ids)
        for dst,src in zip(self.past,past,strict=True):
            for a,b in zip(dst,src,strict=True):
                a.copy_(b)
        self.local.copy_(ref)
        return ref

    def intact(self,j):
        ids,past,ref=self.records[j]
        return torch.equal(self.ids,ids) and equal_cache(self.past,past) and torch.equal(self.local,ref)

    def full(self):
        return scores(self.net,self.ids,self.past)

    def digests(self):
        return {str(j):dict(ids=signature((x,)),cache=cache_hash(past),logits=signature((y,)))
                for j,(x,past,y) in self.records.items()}


class Op:
    def __init__(self,c,tag,x,handle):
        self.x=x
        self.batch=b=c["batch"]
        self.vocab=v=c["vocab"]
        self.k=k=c["k"]
        p,side,self.ordered=names(k)[tag]
        self.pr=p
        self.guards=[]
        if p:
            self.y=guard(torch.empty((b,k),dtype=torch.float32,device="cuda"),self.guards)
            self.ix=guard(torch.empty((b,k),dtype=torch.long,device="cuda"),self.guards)
            cap=capacity(dict(pr=p,op="topk",m=b,n=v,inner=1))
            self.work=guard(torch.empty(cap,device="cuda",dtype=torch.uint8),self.guards).zero_()
            self.fn=binary(p,side)
            self.params=FW(stream=torch.cuda.current_stream().cuda_stream,handle=handle,m=b,n=v,inner=1,
                           groups=1,k=k,type=0,flags=0,mode=int(self.ordered),
                           y=self.y.data_ptr(),a=self.ix.data_ptr(),workspace=self.work.data_ptr(),workspace_bytes=cap)
        self.filter=TopKLogitsWarper(k)
        fn=TopKLogitsWarper.__call__
        self.consumer=FunctionType(fn.__code__,dict(fn.__globals__,torch=self),fn.__name__,fn.__defaults__,fn.__closure__)

    def safe(self):
        return all(bool((item==25).all()) for item in self.guards)

    def raw(self,value):
        assert value.is_contiguous() and value.dtype==torch.float32 and value.shape==(self.batch,self.vocab)
        if not self.pr:
            return torch.topk(value,self.k)
        self.params.x=value.data_ptr()
        submit(self.fn,self.params)
        return self.y,self.ix

    def topk(self,value,k):
        assert k==self.k and self.actual is None
        values,ids=self.actual=self.raw(value)
        if not self.ordered and self.k>1:
            return values.amin(-1,keepdim=True),None
        return values,ids

    def __call__(self,stage):
        x=self.x
        value=x.full() if stage=="model" else x.local
        if stage=="op":
            v,i=self.raw(value)
            return value,v,i,None
        self.actual=None
        filtered=self.consumer(self.filter,x.ids,value)
        v,i=self.actual
        self.actual=None
        return value,v,i,filtered


def reference(c,x,y):
    values,ids=torch.topk(y,c["k"])
    filtered=TopKLogitsWarper(c["k"])(x.ids,y)
    # A full sort, not topk itself, determines the independent reference threshold.
    assert torch.equal(values,y.sort(dim=-1,descending=True).values[:,:c["k"]])
    cut=values[:,-1:]
    assert torch.equal(filtered,y.masked_fill(y<cut,-float("inf")))
    ties=(y==cut).sum(-1).tolist()
    kept=filtered.isfinite().sum(-1).tolist()
    return (y,values,ids,filtered),dict(logits=signature((y,)),result=signature((filtered,)),
                   kept=kept,ties=ties,cut=cut.flatten().tolist())


def verify_output(ys,want,arm,op_only):
    raw,values,ix,out=ys
    logits,expected,ids,filtered=want
    assert raw.shape==logits.shape and values.shape==expected.shape and ix.shape==ids.shape
    assert values.dtype==raw.dtype==torch.float32 and ix.dtype==torch.long
    assert (out is None)==op_only
    in_range=bool(((ix>=0)&(ix<raw.size(-1))).all())
    order=ix.sort(-1).values
    unique=bool((order[:,1:]!=order[:,:-1]).all())
    exact=in_range and torch.equal(raw.gather(-1,ix),values)
    vals=values.sort(dim=-1,descending=True).values if arm=="40941_set" else values
    check=dict(raw=torch.equal(raw.view(torch.uint8),logits.view(torch.uint8)),ranked=torch.equal(vals,expected),valid_ids=in_range,
               unique=unique,gather=exact,filtered=True if out is None else torch.equal(out.view(torch.uint8),filtered.view(torch.uint8)))
    # With ties, multiple index lists meet the consumer's contract.
    strict=torch.equal(order,ids.sort(-1).values)
    return dict(**check,valid=all(check.values()),same_set=strict,same_order=torch.equal(ix,ids))
