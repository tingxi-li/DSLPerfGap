"""Drive historical TopK and check the complete output contract, including ties."""
import ctypes as C
from functools import lru_cache
import torch

from .bounds_build import BASE
from .bounds_design import ARMS


@lru_cache(maxsize=None)
def function(name):
    api=C.CDLL(str(BASE/name/"operator.so"),mode=C.RTLD_LOCAL)
    fn=api.limits_topk
    fn.argtypes=[C.c_void_p]*3+[C.c_int]*2+[C.c_uint32]*3+[C.c_int]*3+[C.c_void_p]
    fn.restype=C.c_int
    return fn


def invoke(call,args):
    status=call(*args)
    if status:
        raise RuntimeError(f"TopK launch status {status}")


def make(c,seed):
    dims=tuple(map(int,c["shape"].split("x")))
    g=torch.Generator(device="cuda").manual_seed(seed)
    x=torch.randn(c["count"],device="cuda",dtype=torch.float16 if c["dtype"]==16 else torch.float32,
                  generator=g).reshape(dims)
    assert torch.isfinite(x).all()
    return x


def arguments(x,k,ordered,y,a,tag):
    src,limit=ARMS[tag]
    rank=x.ndim
    assert 1<=rank<=3 and x.is_contiguous() and x.dtype in (torch.float32,torch.float16)
    assert y.dtype==x.dtype and a.dtype==torch.int64 and y.shape==a.shape==x.shape[:-1]+(k,)
    assert all(v.is_contiguous() and v.device==x.device and v.data_ptr()%16==0 for v in (x,y,a))
    return (function(src),(x.data_ptr(),y.data_ptr(),a.data_ptr(),x.element_size()*8,rank,*x.shape,
                           *(1,)*(3-rank),k,int(ordered),limit,torch.cuda.current_stream().cuda_stream))


class Pair:
    def __init__(self,x,c,tag):
        shape=(*x.shape[:-1],c["k"])
        self.out=torch.empty(c["m"]*c["k"]+256,device="cuda",dtype=x.dtype)
        self.index=torch.empty_like(self.out,dtype=torch.int64)
        self.y=self.out[128:-128].view(shape)
        self.a=self.index[128:-128].view(shape)
        self.args=arguments(x,c["k"],c["ordered"],self.y,self.a,tag)
        self.poison()

    def poison(self):
        self.out.fill_(655.)
        self.index.fill_(-66005)
        self.y.fill_(torch.nan)
        self.a.fill_(-1)

    def safe(self):
        return all(bool((part==value).all()) for z,value in ((self.out,655.),(self.index,-66005))
                   for part in (z[:128],z[-128:]))

    def __call__(self):
        invoke(*self.args)


def reference(x,c):
    k=c["k"]
    y=x.sort(dim=-1,descending=True).values
    expected=y[...,:k].clone()
    ties=int((y[...,k-1]==y[...,k]).sum()) if k<y.size(-1) else 0
    unique=int((expected[...,1:]==expected[...,:-1]).any(-1).sum())
    return expected,ties,unique


def assess(x,pair,ref,sorted_output):
    y,a=pair.y,pair.a
    safe=pair.safe()
    bounds=bool(((a>=0)&(a<x.shape[-1])).all())
    ids=a.sort(dim=-1).values
    distinct=bool((ids[...,1:]!=ids[...,:-1]).all())
    lookup=bounds and torch.equal(x.gather(-1,a),y)
    ordered=torch.equal(y,ref)
    values=ordered or (not sorted_output and torch.equal(y.sort(dim=-1,descending=True).values,ref))
    ok=safe and bounds and distinct and lookup and values
    return dict(ok=ok,safe=safe,bounds=bounds,distinct=distinct,lookup=lookup,ordered=ordered,values=values)
