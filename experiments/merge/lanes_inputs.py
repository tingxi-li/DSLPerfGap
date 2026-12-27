"""L. Paired inputs and exact reference implementations for each operator."""
from hashlib import sha256
from math import prod

import numpy as np
import torch

from .lanes_design import ITEMSIZE,draw,output,restore

TYPES={"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32,
       "fp64":torch.float64,"i8":torch.int8,"i64":torch.int64}
PAD=128
TAG=77


def split_hash(parts):
    h=sha256()
    for t in parts:
        for z in t.contiguous().view(-1).split(2**24):
            h.update(z.view(torch.uint8).cpu().numpy().data)
    return h.hexdigest()


def equal(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype:
        return False
    if x.numel()<=2**25 or not x.is_contiguous() or not y.is_contiguous():
        return torch.equal(x,y)
    return all(torch.equal(u,v) for u,v in zip(x.view(-1).split(2**25),y.view(-1).split(2**25),strict=True))


def counts(n,total,kind):
    if kind=="equal":
        assert total%n==0
        t=np.full(n,total//n,np.int64)
    else:
        t=np.zeros(n,np.int64)
        if kind=="front":
            t[0]=total
        elif kind=="stripes":
            m=len(t[::32])
            t[::32]=total//m
            t[0]+=total%m
        else:
            assert kind=="zipf"
            p=np.arange(1,n+1,dtype=np.float64)**(-1.2)
            t=(p*(total/p.sum())).astype(np.int64)
            t[:total-int(t.sum())]+=1
    assert min(t)>=0 and int(t.sum())==total
    return t


def filter_sum(x,weight,s,pad,dil,shape):
    """Direct shifted products in FP32, with small exactly representable integers."""
    kh,kw=weight.shape[-2:]
    ref=torch.zeros(shape,dtype=torch.float32,device=x.device)
    base=torch.nn.functional.pad(x.float(),(pad,)*4) if pad else x.float()
    h,w=shape[-2:]
    for i in range(kh):
        for j in range(kw):
            u,v=i*dil,j*dil
            patch=base[:,:,u:u+h*s:s,v:v+w*s:s]
            coeff=weight[:,0,i,j].float().view(1,-1,1,1)
            ref.addcmul_(patch,coeff)
    return ref.to(x.dtype)


def gather_reference(x,index):
    # 'take' uses a different flat indexing kernel. Limit temporary offsets.
    cols=prod(x.shape[1:])
    out=x.new_empty((len(index),cols))
    width=torch.arange(cols,device=x.device)
    step=max(1,2**22//cols)
    for i in range(0,len(index),step):
        linear=index[i:i+step,None].long()*cols+width
        torch.take(x,linear,out=out[i:i+step])
    return out.reshape(len(index),*x.shape[1:])


def make_inputs(q,r,device="cuda"):
    seed=draw(q,r)
    rng=torch.Generator(device=device).manual_seed(seed)
    cpu=torch.Generator().manual_seed(seed)
    job=restore(q)
    op=q["op"]
    shape,params,d,values,layout=job
    dt=TYPES[d]
    assert dt.itemsize==ITEMSIZE[d]
    def integer(size):
        return torch.randint(-1,2,size,dtype=torch.int8,device=device,generator=rng).to(dt)
    def rand(size):
        return torch.rand(size,device=device,generator=rng)
    guards=[]
    meta={}
    index_len=0
    aux=torch.empty(0,device=device,dtype=torch.int64)
    hash_parts=None
    if op=="repeat":
        n,=shape
        total,=params
        repeats=counts(n,total,values)
        x=torch.from_numpy(repeats).to(device)
        aux=torch.from_numpy(repeats.cumsum()).to(device)
        ref=torch.from_numpy(np.repeat(np.arange(n,dtype=np.int64),repeats)).to(device)
        meta=dict(active=int((repeats>0).sum()),largest=int(repeats.max()))
    elif op=="cumsum":
        m,n=shape
        # A sign vector per axis. Compute prefixes once in Int64 on the host.
        def signs(size):
            return torch.randint(0,2,(size,),generator=cpu,dtype=torch.int32).mul_(2).sub_(1)
        left,series=signs(m),signs(n)
        prefix=series.cumsum(0,dtype=torch.int64)
        x=left.to(device,dt)[:,None]*series.to(device,dt)[None,:]
        ref=left.to(device,dt)[:,None]*prefix.to(device,dt)[None,:]
        assert n<=2**24
        hash_parts=(left,series)
        meta=dict(rows=m,length=n,recipe="sign-product")
    elif op=="histc":
        bins,=params
        x=rand(shape)
        if values=="narrow":
            x.mul_(.01)
        elif values=="spike":
            x.fill_(.5)
        else:
            assert values=="wide"
        bucket=(x.cpu().numpy()*np.float32(bins)).astype(np.int32)
        np.minimum(bucket,bins-1,out=bucket)
        c=np.bincount(bucket,minlength=bins)
        assert int(c.sum())==prod(shape)
        assert np.array_equal(c.astype(np.float32).astype(np.int64),c)
        ref=torch.from_numpy(c.astype(np.float32)).to(device)
        meta=dict(active=int((c>0).sum()),largest=int(c.max()))
    elif op=="depthwise":
        kh,kw,s,pad,dil=params
        x=integer(shape)
        aux=integer((shape[1],1,kh,kw))
        params=(s,pad,dil)
        ref=filter_sum(x,aux,s,pad,dil,output(q["pr"],job))
    elif op=="triangle":
        upper,k,inplace=params
        x=rand(shape).mul_(10).to(dt)
        i=torch.arange(shape[-2],device=device)
        j=torch.arange(shape[-1],device=device)
        diag=j[None,:]-i[:,None]
        keep=(diag>=k if upper else diag<=k)
        ref=torch.where(keep,x,0)
    else:
        assert op in ("gather","select")
        n,mode=params
        if values=="script":
            x=torch.randn(shape,generator=cpu).to(dt).to(device)
            reps=torch.randint(100,1600,(24,),generator=rng,device=device).cpu()
            meta["repeats"]=reps.tolist()
            idx=torch.from_numpy(np.repeat(np.arange(24,dtype=np.int64),reps.numpy())).to(device)
        else:
            x=rand(shape).to(dt)
            if op=="gather" and mode==1:
                assert shape==(16,2,16)
                idx=torch.randint(2,(16,),generator=rng,device=device)
            else:
                idx=torch.randint(shape[0],(n,),generator=rng,device=device)
                if values=="one":
                    idx.zero_()
                elif values=="sorted":
                    idx=idx.sort().values
                else:
                    assert values=="uniform"
        index_len=len(idx)
        if op=="gather" and mode==1:
            ref=x.cpu()[torch.arange(len(idx)),idx.cpu()].unsqueeze(1).to(device)
            aux=idx.view(16,1,1).expand(16,1,16)
            params=(1,)
        else:
            ref=gather_reference(x,idx)
            if op=="select":
                aux=idx.to(torch.int32) if mode==32 else idx
                params=()
            else:
                aux=idx.view(-1,1).expand(ref.shape)
                if layout=="dense":
                    aux=aux.contiguous()
                params=(0,)
        if q["xoff"]:
            offset=PAD+q["xoff"]
            backing=x.new_full((x.numel()+offset+PAD,),TAG)
            guards.extend([backing[:offset],backing[-PAD:]])
            x=backing[offset:-PAD].view_as(x).copy_(x)
        meta.update(indices=index_len,distinct=int(idx.unique().numel()),istride=list(aux.stride()))
        hash_parts=(x,idx)
    assert tuple(x.shape)==shape and x.dtype==ref.dtype==dt
    assert tuple(ref.shape)==output(q["pr"],job,index_len)
    storage=x.new_full((ref.numel()+2*PAD,),TAG)
    guards.extend([storage[:PAD],storage[-PAD:]])
    y=storage[PAD:-PAD].view_as(ref)
    assert x.data_ptr()%16==q["xoff"]*x.element_size()%16 and y.data_ptr()%16==0
    meta["source"]=split_hash(hash_parts if hash_parts is not None else (x,aux))
    return (y,x,aux,list(params)),ref,guards,meta
