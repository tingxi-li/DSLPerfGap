"""Exact call contracts in eight consumers and real activation capture."""
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import framework as fw, ggml, lanes, ort
from .framework_data import guard
from .lm_inputs import signature
from .unflagged_assets import targets,predictions
from .unflagged_plan import (ARG,SCAN,MASK,LOG,FOUR,THREE,DW,PRE,TEXT,sites)
from .warper_call import Inputs


def load_pair(p):
    if p in (DW,MASK,SCAN):
        ref,ops=lanes.load(p)
        return [(x["revision"],x["compiled"]) for x in ref],ops
    if p in (FOUR,THREE):
        rows=ort.manifest()
    elif p in (PRE,LOG):
        rows=fw.manifest()
    else:
        assert p==ARG
        rows=[ggml.library(p,side)[1] for side in ("old","new")]
        return [(t["sha"],t["library"]) for t in rows],{}
    return [(x["revision"],x.get("library",x.get("compiled"))) for x in rows if int(x["pr"])==p],{}


def selector(scores,idx,apply):
    from transformers import TopPLogitsWarper
    op=TopPLogitsWarper(.9)
    if apply is None:
        return op(idx,scores)
    def scan(x,dim):
        assert dim==-1 and x.dtype==torch.float32
        return apply("cumsum",x,(),lambda:torch.cumsum(x,dim))
    with patch.object(torch.Tensor,"cumsum",scan):
        return op(idx,scores)


def language(c,net,ids):
    p=c["pr"]
    if p==MASK:
        tokens=torch.tensor([t[:c["length"]] for t in ids[:c["batch"]]],device="cuda")
        saved=tokens.clone()
        def run(apply):
            b,n=tokens.shape
            dtype=torch.float16
            x=torch.full((b,n,n),torch.finfo(dtype).min,device="cuda",dtype=dtype)
            mask=apply("triangle",x,(),lambda:torch.triu(x,diagonal=1))
            scores=net(input_ids=tokens,attention_mask=mask[:,None],logits_to_keep=1,use_cache=False).logits
            return (scores[:,-1,:].float(),)
        return run,lambda:torch.equal(tokens,saved),dict(ids=signature((tokens,)))
    inputs=Inputs(net,c,{0:ids[:c["batch"]]})
    def run(apply):
        scores=inputs.full()
        if p==SCAN:
            y=selector(scores,inputs.ids,None if apply is native else apply)
        elif p==LOG:
            y=apply("logsoftmax",scores,(),lambda:F.log_softmax(scores,dim=-1))
        else:
            assert p==ARG
            y=apply("argmax",scores,(),lambda:torch.argmax(scores,dim=-1,keepdim=True).int())
        return (y,)
    return run,lambda:inputs.intact(0),inputs.digests()["0"]


def dense_head(name,mod,apply,features):
    # SSDScoringHead materializes the exact same order by reshaping a
    # non-contiguous five-dimensional view. Do not replace 1 x 1 views.
    collected=[]
    for j,feature in enumerate(features):
        x=mod._get_result_from_module_list(feature,j)
        b,c,h,w=x.shape
        if h*w>1:
            def original():
                return x.permute(0,2,3,1).contiguous()
            y=apply(name+"."+str(j),x,(),original)
        else:
            y=x.permute(0,2,3,1)
        collected.append(y.view(b,-1,mod.num_columns))
    return torch.cat(collected,dim=1)


def invoke(p,k,layer,fn,apply,x):
    if p==PRE:
        assert layer.num_parameters==x.size(1)
        params=(layer.weight,)
    else:
        assert p==DW and layer.bias is None and layer.padding_mode=="zeros"
        assert layer.groups==x.size(1)==layer.out_channels and layer.kernel_size==(3,3)
        assert all(z[0]==z[1] for z in (layer.stride,layer.padding,layer.dilation))
        params=(layer.weight,layer.stride[0],layer.padding[0],layer.dilation[0])
    return apply(k,x,params,lambda:fn(x))


def image(c,net,pixels):
    m,p=c["model"],c["pr"]
    layers=targets(net,m)
    saved=pixels.clone()
    def run(apply):
        with ExitStack() as stack:
            if apply is not native:
                for k,layer in layers.items():
                    if p in (FOUR,THREE):
                        fn=partial(dense_head,k,layer,apply)
                    else:
                        fn=partial(invoke,p,k,layer,layer.forward,apply)
                    stack.enter_context(patch.object(layer,"forward",fn))
            return predictions(net,m,pixels)
    return run,lambda:torch.equal(pixels,saved),dict(pixels=signature((pixels,)))


def native(name,x,params,reference):
    return reference()


def watch(c,run):
    values=[]
    expected=sites(c)
    def capture(name,x,params,ref):
        key=expected[len(values)]
        assert x.is_contiguous() and key==dict(name=name,shape=list(x.shape)),(key,name,x.shape,x.stride())
        y=ref()
        assert y.is_contiguous()
        values.append((x.clone(),params,y.clone()))
        return y
    result=run(capture)
    assert len(values)==len(expected)
    return result,values


def details(values):
    return [dict(index=j,shape=list(x.shape),out=list(y.shape),dtype=str(x.dtype),
                 args=[list(v.shape) if isinstance(v,torch.Tensor) else v for v in params],
                 input=signature((x,)),output=signature((y,)))
            for j,(x,params,y) in enumerate(values)]


class Application:
    """Allocate separate protected outputs per occurrence, outside every graph."""
    def __init__(self,c,arm,phase,values,ops,handle,stack):
        self.c,self.p,self.arm,self.phase=c,c["pr"],arm,phase
        self.ops,self.handle,self.stack=ops,handle,stack
        self.guards=[]
        self.keys=sites(c)
        self.out=[guard(y,self.guards) for _,_,y in values]
        self.index=0
        self.workspace=None
        if self.p in (PRE,LOG):
            n=max(fw.capacity(dict(pr=self.p,op=c["op"],m=x.size(0),n=x.size(1),
                                   inner=x.numel()//(x.size(0)*x.size(1)))) for x,a,y in values)
            self.workspace=guard(torch.empty(n,device="cuda",dtype=torch.uint8),self.guards).zero_()
        self.expected=1 if phase=="site" else len(values)
        self.weights={j:a[0].clone() for j,(_,a,_) in enumerate(values) if a}

    def intact(self,values):
        return bool(all(torch.equal(q,values[j][1][0]) for j,q in self.weights.items())
                    and all(torch.all(x==25) for x in self.guards))

    def poison(self):
        for y in self.out:
            y.fill_(torch.nan if y.is_floating_point() else -1)

    def function(self,run,values):
        def full():
            self.index=0
            if self.phase in ("local","site"):
                out=tuple(self.apply(key["name"],x,args,None)
                          for key,(x,args,y) in zip(self.keys[:self.expected],values[:self.expected],strict=True))
            else:
                out=run(self.apply)
            assert self.index==self.expected
            return out
        return full

    def apply(self,k,x,params,unused):
        p=self.p
        j=self.index
        assert self.keys[j]==dict(name=k,shape=list(x.shape)) and x.is_contiguous()
        self.index+=1
        side="new" if self.arm=="new" and (self.phase!="first" or j==0) else "old"
        y=self.out[j]
        b,n=x.shape[:2]
        if p==ARG:
            assert x.dtype==torch.float32 and y.dtype==torch.int32
            ggml.args(p,dict(n=n,m=b,y=1,z=1,stride=1,k=0),side,x,None,y)()
        elif p in (DW,MASK,SCAN):
            if p==DW:
                z,*args=params
            else:
                z,args=x,([1,1,0] if p==MASK else [])
            self.ops[side](y,x,z,args)
        elif p in (FOUR,THREE):
            shape=list(x.shape) if p==FOUR else [b,n,x.shape[2]*x.shape[3]]
            perm=[0,2,3,1] if p==FOUR else [0,2,1]
            q=dict(pr=p,op="transpose",shape=shape,out=[shape[t] for t in perm],
                   extra=[perm],opt=[x.element_size()])
            ort.bind(self.stack,q,side,[x],[y],self.guards,[],[])()
        else:
            assert p in (LOG,PRE) and x.dtype==torch.float32
            stream=torch.cuda.current_stream().cuda_stream
            q=fw.FW(stream=stream,handle=self.handle,x=x.data_ptr(),y=y.data_ptr(),
                    scale=params[0].data_ptr() if p==PRE else None,
                    m=b,n=n,inner=x.numel()//(b*n),groups=1,k=1,type=0,mode=int(p==PRE),
                    workspace=self.workspace.data_ptr(),workspace_bytes=self.workspace.numel())
            fw.submit(fw.binary(p,side),q)
        return y
