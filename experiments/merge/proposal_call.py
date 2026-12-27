"""Use the real Torchvision call sites, including split views with offsets."""
from contextlib import contextmanager
from unittest.mock import patch
import torch

from .bounds_call import Pair as BasePair,function,invoke
from .bounds_design import ARMS as CODE
from .lm_inputs import signature
from .proposal_design import ALL,LEVELS,schedule

NATIVE=torch.Tensor.topk


def parameters(x,k,y,a,tag):
    src,cap=CODE[tag]
    return (function(src),(x.data_ptr(),y.data_ptr(),a.data_ptr(),x.element_size()*8,
                           2,1,x.shape[1],1,k,1,cap,torch.cuda.current_stream().cuda_stream))


def execute(tag,x,k):
    if tag=="native":
        return NATIVE(x,k,dim=1)
    y=torch.empty(1,k,dtype=x.dtype,device=x.device)
    a=torch.empty(1,k,dtype=torch.int64,device=x.device)
    invoke(*parameters(x,k,y,a,tag))
    return y,a


class Guarded(BasePair):
    def __init__(self,x,k,tag):
        self.out=torch.empty(k+256,device=x.device,dtype=x.dtype)
        self.index=torch.empty_like(self.out,dtype=torch.int64)
        self.y=self.out[128:-128].view(1,k)
        self.a=self.index[128:-128].view(1,k)
        self.args=parameters(x,k,self.y,self.a,tag)
        self.poison()


def describe(x,k):
    assert x.is_cuda and x.is_contiguous() and x.ndim==2 and x.size(0)==1
    assert x.dtype in (torch.float16,torch.float32) and x.data_ptr()%x.element_size()==0
    assert 1<k<=min(x.size(1),2048)
    return dict(n=x.size(1),k=k,stride=list(x.stride()),offset=x.storage_offset(),mod16=x.data_ptr()%16,
                dtype=x.element_size()*8,score=signature([x]))


class Observation:
    """Keep the original RPN scores alive through the isolated and graph experiments."""
    def __init__(self,model,net,fn,limit):
        original=net.rpn._get_top_n_idx
        self.levels=[]
        self.views=[]
        self.method=original
        self.seen=0

        def wrapper(scores,anchors):
            self.seen+=1
            self.scores=scores
            self.sizes=list(anchors)
            self.indices=original(scores,anchors)
            return self.indices

        def record(x,k,dim=None,largest=True,sorted=True):
            assert dim==1 and largest and sorted and isinstance(k,int)
            self.levels.append(describe(x,k))
            y,a=NATIVE(x,k,dim=1)
            self.views.append((x,y,a))
            return y,a

        with patch.object(net.rpn,"_get_top_n_idx",wrapper),patch.object(torch.Tensor,"topk",record):
            self.output=fn()
        assert self.seen==1 and len(self.levels)==LEVELS[model]
        assert self.sizes==[t["n"] for t in self.levels]
        assert [min(n,limit) for n in self.sizes]==[t["k"] for t in self.levels]
        assert torch.isfinite(self.scores).all()
        self.scores_hash=signature([self.scores])
        self.index_hash=signature([self.indices])
        self.check()

    def check(self):
        assert self.scores_hash==signature([self.scores])
        for x,(q,_,_) in zip(self.scores.split(self.sizes,1),self.views,strict=True):
            assert x.data_ptr()==q.data_ptr() and x.stride()==q.stride()

    def select(self):
        return self.method(self.scores,self.sizes)


class Switch:
    def __init__(self,obs):
        self.obs=obs
        self.count=len(obs.levels)
        self.rules={q:schedule(q,self.count) for q in ALL}
        self.total=0
        self.pos=0
        self.record=False
        self.arm=None

    def set(self,arm):
        assert self.pos in (0,self.count)
        self.pos=0
        self.arm=arm
        self.out=[]

    def done(self):
        assert self.pos==self.count

    def call(self,x,k,dim=None,largest=True,sorted=True):
        i=self.pos
        c=self.obs.levels[i]
        assert dim==1 and largest and sorted and c["k"]==k and x.shape==(1,c["n"])
        assert x.is_cuda and x.is_contiguous() and x.element_size()*8==c["dtype"]
        if self.record:
            assert describe(x,k)==c
        tag=self.rules[self.arm][i]
        out=execute(tag,x,k)
        if self.record:
            self.out.append(out)
        self.pos+=1
        self.total+=1
        return out

    @contextmanager
    def active(self):
        def wrapped(*args,**kwargs):
            return self.call(*args,**kwargs)
        with patch.object(torch.Tensor,"topk",wrapped):
            yield self


def describe_out(output):
    targets,=output
    names=sorted(targets)
    assert set(names) in ({"boxes","labels","scores"},{"boxes","labels","scores","masks"})
    assert all(torch.isfinite(v).all() for v in targets.values())
    n=len(targets["boxes"])
    assert all(v.shape[0]==n for v in targets.values())
    return dict(n=n,fields=names,hash=signature([targets[key] for key in names]))


def agreement(ref,values):
    return len(ref)==len(values) and ref[0].keys()==values[0].keys() and all(
        ref[0][k].dtype==values[0][k].dtype and torch.equal(v,values[0][k]) for k,v in ref[0].items())
