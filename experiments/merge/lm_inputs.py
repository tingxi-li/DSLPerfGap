"""M. Synthetic semantic references for six operators and matched workload pairs."""
from functools import partial
from hashlib import sha256
import math

import torch
import triton
import triton.language as tl

from .lm_design import cdiv,draw,power,restore

DT={"int64":torch.int64,"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}
TOL={"fp32":(1.e-5,1.e-5),"fp16":(.002,.002),"bf16":(.016,.016)}


@triton.jit
def _draws(seed,offset,out,n:tl.constexpr):
    i=tl.program_id(0)*32+tl.arange(0,32)
    mask=i<n
    rand=tl.rand(tl.load(seed+i,mask,0),tl.load(offset+i,mask,0).to(tl.int32))
    tl.store(out+i,rand,mask)


def signature(values):
    h=sha256()
    for x in values:
        h.update(str((list(x.shape),str(x.dtype))).encode())
        for b in x.reshape(-1).split(2**23):
            h.update(b.contiguous().view(torch.uint8).cpu().numpy().data)
    return h.hexdigest()


def basic_stats(ref):
    return dict(size=sum(a.numel() for a in ref),shapes=[list(t.shape) for t in ref],
                types=[str(t.dtype) for t in ref])


def compare_exact(y,reference):
    assert len(y)==len(reference)
    good=[a.dtype==b.dtype and torch.equal(a,b) for a,b in zip(y,reference,strict=True)]
    bad=sum(int((a!=b).sum()) for ok,a,b in zip(good,y,reference,strict=True) if not ok)
    return dict(valid=all(good),bad=bad,exact=good)


def compare_real(y,reference,dtype):
    assert basic_stats(y)==basic_stats(reference)
    a,b=y[0],reference[0]
    atol,rtol=TOL[dtype]
    maximum,fraction,bad,absolute=0.,0.,0,0
    for xx,yy in zip(a.reshape(-1).split(2**22),b.reshape(-1).split(2**22),strict=True):
        diff=(xx.float()-yy.float()).abs()
        err=diff/(atol+rtol*yy.float().abs())
        if not torch.isfinite(err).all():
            return dict(valid=False,bad=a.numel(),finite=False)
        maximum=max(maximum,float(diff.max()))
        fraction=max(fraction,float(err.max()))
        bad+=int((err>1).sum())
        absolute+=int((diff>.001+.00001*yy.float().abs()).sum())
    aux=compare_exact(y[1:],reference[1:])
    return dict(valid=bad==0 and aux["valid"],finite=True,bad=bad+aux["bad"],max_abs=maximum,
                fraction=fraction,abs1e3=absolute,aux=aux["valid"],strict=fraction<=.5 and aux["valid"])


def compare_order(y,ids,count):
    # Only the set of assignments in each nonempty segment is observable.
    order,start,end=y
    n=ids.numel()
    assert start.shape==end.shape==count.shape and order.shape==(n,)
    assert all(t.dtype==torch.int64 for t in y)
    ok=torch.equal(order.sort().values,torch.arange(n,device=order.device))
    offsets=count.cumsum(0)
    counts=torch.equal(end-start,count)
    edges=bool(((start>=0)&(end<=n)&((count==0)|(offsets==end))).all())
    segments=False
    if ok:
        segments=torch.equal(ids.flatten()[order],ids.flatten().sort().values)
    valid=ok and counts and edges and segments
    return dict(valid=valid,bad=int(not valid),permutation=ok,counts=counts,edges=edges,segments=segments)


def lengths(x,where):
    q=torch.tensor(x.q,device=where)
    kv=q+torch.tensor(x.prefix,device=where)
    return q.cumsum(0)-q,q,kv.cumsum(0)-kv,kv


def offsets(x,where):
    b=len(x.q)
    pages=cdiv(max(n+h for n,h in zip(x.q,x.prefix,strict=True)),x.page)
    z=torch.arange(b*pages,device=where).reshape(pages,b).t().contiguous()
    assert z.stride(0)==pages or b==1
    return z


def fill_offsets(x,where):
    # The predecessor also reads the leading stride as the page count.
    # Match the upstream broadcast construction, including singleton rows.
    b=len(x.q)
    p=cdiv(max(n+h for n,h in zip(x.q,x.prefix,strict=True)),x.page)
    batches=torch.arange(b,device=where)
    page=torch.arange(p,device=where)
    table=batches[:,None]+page[None,:]*b
    table=table.view(-1).view(b,p)
    assert table.stride()==(p,1)
    return table


def rows(x,where,prefix):
    # Physical block number times page size plus token within the page.
    b=len(x.q)
    pos=[]
    for j,(n,k) in enumerate(zip(x.q,x.prefix,strict=True)):
        indices=torch.arange(k if prefix else 0,n+k,device=where)
        pos.append(((indices//x.page)*b+j)*x.page+indices%x.page)
    return torch.cat(pos)


def in_layout(t,layout):
    assert layout in ("bshd","bhsd")
    return t if layout=="bshd" else t.transpose(1,2).contiguous()


def attention_reference(q,k,v,x):
    # Explicit bounded-memory dense reference in FP32. All positions included.
    result=[]
    for nq,hist in zip(x.q,x.prefix,strict=True):
        nk=nq+hist
        keys=k[:nk].transpose(0,1).float()
        values=v[:nk].transpose(0,1).float()
        reps=x.h//x.kv
        for off in range(0,nq,256):
            queries=q[off:min(nq,off+256)].float().transpose(0,1)
            length=queries.shape[1]
            m=queries.reshape(x.kv,reps*length,x.dim)@keys.transpose(1,2)
            m=m.reshape(x.h,length,nk)/math.sqrt(x.dim)
            if x.causal and nq>1:
                forbidden=torch.arange(nk,device=m.device)[None,:]>(hist+off+torch.arange(length,device=m.device))[:,None]
                m.masked_fill_(forbidden,-torch.inf)
            weights=m.softmax(dim=-1).reshape(x.kv,reps*length,nk)
            o=(weights@values).reshape(x.h,length,x.dv).transpose(0,1)
            result.append(o.to(q.dtype))
        q,k,v=q[nq:],k[nk:],v[nk:]
    assert q.numel()==k.numel()==v.numel()==0
    return torch.cat(result)


def scores(x,g):
    n,d=x.q[0],x.dim
    form=x.values
    prob=torch.zeros(n,d,dtype=torch.float32,device=g.device)
    if form=="fixture":
        select=[4,2]*30 if d==8 else [500,1500]
        prob[torch.arange(n),select]=1
    elif form=="front":
        prob[:,0]=1
    elif form in ("flat","tail"):
        k=int(form=="tail")
        w=d-k
        mass=.5 if k else 1.
        a=power(w)
        prob[:,:k]=.5
        prob[:,k:]=mass/a
        prob[:,k:k+a-w]=2*mass/a
        assert bool((prob[:,1:]<=prob[:,:-1]).all())
    else:
        raise ValueError(form)
    pt=prob.to(DT[x.dtype])
    assert torch.equal(pt.float(),prob) and bool((prob.sum(1)==1).all())
    return pt


def sample_ref(prob,indices,seeds,offsets):
    n=prob.shape[0]
    uniform=torch.empty(n,device=prob.device,dtype=torch.float32)
    _draws[(cdiv(n,32),)](seeds,offsets,uniform,n=n)
    assert bool(((uniform>=0)&(uniform<=1)).all())
    picks=torch.searchsorted(prob.double().cumsum(1),uniform.double()[:,None]).flatten()
    assert bool((picks<prob.shape[1]).all())
    return indices.gather(1,picks[:,None]).flatten(),picks


class Task:
    """Keep inputs live for all direct calls, captures, and correctness checks."""
    def __init__(self,q,r,where="cuda"):
        self.q=q
        self.x=x=restore(q)
        self.where=where
        self.dt=DT[x.dtype]
        self.g=torch.Generator(device=where).manual_seed(draw(q,r))
        self.mutable=()
        self.meta={}
        self.guards=[]
        self.kw={}
        getattr(self,"make_"+q["op"])()
        self.frozen=tuple(t for t in self.args if torch.is_tensor(t) and all(t is not z for z in self.mutable))
        self.pristine=tuple(t.clone() for t in self.frozen)
        self.meta.update(input=signature(self.frozen),pointers=[t.data_ptr()%16 for t in self.frozen],
                         strides=[list(t.stride()) for t in self.frozen],**basic_stats(self.ref))
        self.reset()

    def out(self,shape,typ=None):
        typ=typ or self.dt
        pool=torch.empty(math.prod(shape)+512,device=self.where,dtype=typ)
        pool.fill_(217)
        self.guards.extend((pool[:256],pool[-256:]))
        return pool[256:-256].view(shape)

    def intact(self):
        return all(torch.equal(a,b) for a,b in zip(self.frozen,self.pristine,strict=True)) and \
               all(bool((x==217).all()) for x in self.guards)

    def reset(self):
        for t in self.mutable:
            t.fill_(0 if self.q["op"]=="fill" else torch.nan)

    def call(self,f):
        y=f(*self.args,**self.kw)
        if self.mutable:
            assert y is None or y is self.mutable[0]
            return self.mutable
        return y if isinstance(y,tuple) else (y,)

    def make_expert(self):
        x=self.x
        n,k,e=x.q[0],x.h,x.dim
        if x.values=="uniform":
            ids=torch.rand((n,e),device=self.where,dtype=torch.float16,generator=self.g).topk(k).indices
        elif x.values=="hot":
            ids=torch.arange(k,device=self.where).repeat(n,1)
        else:
            assert x.values=="cyclic"
            ids=torch.arange(n*k,device=self.where).view(n,k)%e
        counts=torch.bincount(ids.flatten(),minlength=e)
        assert bool((ids.sort(1).values.diff(dim=1)>0).all())
        self.meta.update(active=int((counts>0).sum()),maximum=int(counts.max()),mean=n*k/e)
        self.args=(ids,e)
        end=counts.cumsum(0)
        self.ref=(ids.flatten().argsort(),end-counts,end)
        self.compare=partial(compare_order,ids=ids,count=counts)

    def make_rms(self):
        x=self.x
        def rand(*dims):
            return torch.empty(*dims,device=self.where,dtype=self.dt).normal_(0,.5,generator=self.g)
        v=rand(x.q[0],x.h,x.dim)
        w=rand(x.dim)
        if x.layout!="dense":
            assert x.layout in ("key","query") and x.dim==128
            start=0 if x.layout=="query" else 16
            view=torch.zeros((x.q[0],32,x.dim),device=self.where,dtype=self.dt)[:,start:start+x.h]
            view.copy_(v)
            v=view
        add=rand(*v.shape) if x.residual else None
        t=v+add if x.residual else v
        yy=t.double()
        out=w.double()*yy*torch.rsqrt((yy*yy).mean(-1,keepdim=True)+1.e-6)
        self.ref=(out.to(self.dt),)+((t,) if x.residual else ())
        self.args=(v,w,1.e-6,add)
        self.compare=partial(compare_real,reference=self.ref,dtype=x.dtype)
        self.meta.update(contiguous=v.is_contiguous(),offset=v.storage_offset())

    def make_sample(self):
        x=self.x
        n,d=x.q[0],x.dim
        pr=scores(x,self.g)
        seeds,off=torch.randint(1000,2000,(2,n),device=self.where,generator=self.g).unbind()
        ix=torch.stack([torch.randperm(d,device=self.where,generator=self.g) for _ in range(n)])
        out,pos=sample_ref(pr,ix,seeds,off)
        self.ref=(out,)
        self.meta.update(first=int((pos<128).sum()),last=int(pos.max()),blocks=int((pos//128+1).sum()),
                         sorted=bool((pr[:,1:]<=pr[:,:-1]).all()),support=int((pr[0]>0).sum()))
        self.args=(pr,seeds,off,ix)
        self.compare=partial(compare_exact,reference=self.ref)

    def make_fill(self):
        x=self.x
        total=sum(x.q)
        start,n,_,kv=lengths(x,self.where)
        idx=rows(x,self.where,True)
        pages=fill_offsets(x,self.where)
        locations=pages.numel()*x.page
        d=x.dim*x.bits//8
        physical=(pages.numel(),x.page,x.h)
        shape=physical if x.layout=="bshd" else (physical[0],physical[2],physical[1])
        cache=[]; extras=[]; scales=[]; refs=[]; vals=[]
        assert len(idx)==total and int(idx.max())<locations and idx.unique().numel()==total
        for _ in range(2):
            raw=torch.randint(0,1<<x.bits,(total,x.h,x.dim),device=self.where,
                              dtype=torch.uint8,generator=self.g)
            raw[:,:,0]=0
            raw[:,:,-1]=(1<<x.bits)-1
            zp=1<<(x.bits-1)
            vals.append((raw.float()-zp)/zp)
            pack=raw if x.bits==8 else raw[:,:,:d]+raw[:,:,d:]*16
            expected=torch.zeros((locations,x.h,d),device=self.where,dtype=torch.uint8)
            expected.index_copy_(0,idx,pack)
            ex=torch.zeros((locations,x.h,2),device=self.where)
            ex[idx,:,0]=1/zp
            ex[idx,:,1]=zp
            cache.append(self.out((*shape,d),torch.uint8))
            scales.append(self.out((*shape,2)))
            refs.append(in_layout(expected.view(*physical,d),x.layout))
            extras.append(in_layout(ex.view(*physical,2),x.layout))
        self.ref=tuple(refs+extras)
        self.mutable=tuple(cache+scales)
        self.args=(*vals,*cache,start,n,kv,max(x.q),pages,*scales,x.bits,x.layout)
        self.compare=partial(compare_exact,reference=self.ref)
        self.meta.update(pages=pages.numel(),rows=total,locations=locations)

    def attention(self,paged):
        x=self.x
        total=sum(x.q)
        nt=total+sum(x.prefix)
        def inputs(n,h,d):
            f=torch.rand if x.values=="random" else torch.randn
            z=f((n,h,d),dtype=self.dt,generator=self.g,device=self.where)
            return z if x.values=="random" else z*.5
        q=inputs(total,x.h,x.dim)
        k=inputs(nt,x.kv,x.dim)
        v=inputs(nt,x.kv,x.dv)
        self.ref=(attention_reference(q,k,v,x),)
        self.compare=partial(compare_real,reference=self.ref,dtype=x.dtype)
        output=self.out(self.ref[0].shape)
        self.mutable=(output,)
        a,b,c,d=lengths(x,self.where)
        if paged:
            table=offsets(x,self.where)
            slots=rows(x,self.where,False)
            assert len(slots)==nt
            def convert(data):
                buf=data.new_zeros(table.numel()*x.page,*data.shape[1:])
                buf.index_copy_(0,slots,data)
                return in_layout(buf.view(table.numel(),x.page,*data.shape[1:]),x.layout)
            self.args=(q,convert(k),convert(v),output,table,d)
            self.kw=dict(kv_layout=x.layout)
        else:
            def dense(data):
                if x.layout=="hsd":
                    return data.transpose(0,1).contiguous()
                return data
            self.args=(q,dense(k),dense(v),output,a,b,c,d)
            self.kw=dict(kv_layout=x.layout,max_seqlen=max(x.q),causal=bool(x.causal))
        self.meta.update(reference=signature(self.ref),tokens=nt)

    def make_prefill(self):
        self.attention(False)

    def make_decode(self):
        self.attention(True)
