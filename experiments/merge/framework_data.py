"""Construct deterministic forward inputs and separate reference results."""
import math
import torch

from .framework_public import F,H,B

KIND={F:torch.float32,H:torch.float16,B:torch.bfloat16}
EPS=1.e-5
# Absolute and relative limits for every output element. Statistics use fp32.
BOUNDS={F:(5.e-5,5.e-5),H:(2.e-3,3.e-3),B:(1.2e-2,1.5e-2),"stats":(2.e-4,2.e-4)}
PAD=512


def guard(t,guards,extend=0):
    count=t.numel()
    buf=torch.full((PAD+count+PAD+extend,),25,dtype=t.dtype,device=t.device)
    guards.extend((buf[:PAD],buf[PAD+count:]))
    return buf[PAD:PAD+count].view(t.shape)


def random_index(n,k,mode,device):
    if mode=="cycle":
        return torch.arange(k,device=device,dtype=torch.int32)%n
    cap=n if mode=="iid" else min(n,16) if mode=="hot16" else 1
    assert mode in ("iid","hot16","same")
    return torch.randint(0,cap,(k,),dtype=torch.int32,device=device)


def samples(shape,kind,device):
    return (torch.randint(-128,129,shape,dtype=torch.int32,device=device)/64).to(kind)


def selection(c,device):
    m,n,k=(c[key] for key in ("m","n","k"))
    order=torch.rand(m,n,device=device).argsort(-1)
    # order maps rank to position, including when the random keys tie.
    # The input itself has no ties. The oracle does not use a TopK implementation.
    ranks=(n//2-torch.arange(n,dtype=torch.float32,device=device))
    x=torch.empty((m,n),device=device).scatter_(1,order,ranks.expand(m,n))
    gold=dict(a=order[:,:k].contiguous())
    if c["pr"]!=10009:
        gold["y"]=ranks[:k].expand(m,k).contiguous()
    if c["pr"]==30403:
        x=x.t().contiguous()
        gold={key:t.t().contiguous() for key,t in gold.items()}
    return dict(x=x),gold,{}


def indexed(c,x,device):
    m,n,w,k,d,op=(c[key] for key in ("m","n","inner","k","dist","op"))
    if op=="gather":
        ids=random_index(n,k,d,device)
        y=x.index_select(1,ids.long())
    elif op=="gather_nd":
        flat=random_index(m*n,k,d,device)
        ids=torch.stack((flat//n,flat%n),dim=-1)
        y=x.view(m*n,w).index_select(0,flat.long())
    else:
        assert op=="segment" and x.dtype==torch.float32
        ids=random_index(k,n,d,device)
        y=torch.zeros(m,k,w,dtype=torch.float64,device=device)
        y.index_add_(1,ids.long(),x.double())
        y=y.float()
    return dict(x=x,ids=ids),dict(y=y),{}


def activation(c,x,device):
    n,w,mode=(c[key] for key in ("n","inner","mode"))
    if mode==2:
        x=x.transpose(1,2).contiguous()
    sz=(1,n,1) if mode==1 else (1,1,n) if mode==2 else (1,n,w) if mode==3 else (1,)
    scale=(torch.randint(-16,33,sz,dtype=torch.int32,device=device)/64).to(x.dtype)
    y=torch.where(x>0,x,x*scale)
    return dict(x=x,scale=scale),dict(y=y),{}


def normal(c,x,device):
    m,n,w,g,p,op=(c[key] for key in ("m","n","inner","groups","pr","op"))
    kind=x.dtype
    scale_kind=torch.float32 if op=="fused_layer" else kind
    weight=(1+torch.randint(-8,9,(n,),dtype=torch.int32,device=device)/32).to(scale_kind)
    bias=(torch.randint(-8,9,(n,),dtype=torch.int32,device=device)/32).to(scale_kind)
    feed=dict(x=x,scale=weight)
    if op!="rms":
        feed["bias"]=bias
    gold,aux={},{}
    if op=="fused_layer":
        residual=samples((m,n),kind,device)
        joined=residual.flatten()
        if p==65711:
            z=samples((n,),kind,device)
            joined=torch.cat((joined,z))
            x=x+z.view(1,n,1)
        feed["ids"]=joined
        # All summands and their sums are exactly representable on this grid.
        x=x+residual.unsqueeze(-1)
        gold["workspace"]=x.reshape(m,n)
    data=x.reshape(m*g,-1).double()
    if op=="rms":
        rstd=torch.rsqrt(data.square().mean(1)+EPS)
        gold.update(a=rstd.float(),y=(data*rstd[:,None]*weight.double()).to(kind))
        return feed,gold,aux
    var,mu=torch.var_mean(data,dim=1,correction=0)
    rstd=torch.rsqrt(var+EPS)
    result=((data-mu[:,None])*rstd[:,None]).view(m,n,w)
    y=result*weight.double().view(1,n,1)+bias.double().view(1,n,1)
    gold["a"]=mu.float()
    expected_rstd=p<20000 or p==65711
    gold["b"]=(rstd if expected_rstd else var).float()
    if p in (76890,77337,78321):
        aux["rstd"]=rstd.float()
    if op=="group" and c["mode"]==1:
        feed["x"]=x.transpose(1,2).contiguous()
        y=y.transpose(1,2)
    if p==65711:
        value=(y*(127/4)).clamp(-127,127)
        gold["y"]=value.round().to(torch.int8)
        aux["continuous"]=value.float()
    else:
        gold["y"]=y.to(kind).contiguous()
    return feed,gold,aux


def tensors(c,device="cuda"):
    op=c["op"]
    if op=="topk":
        return selection(c,device)
    t=KIND[c["t"]]
    shape=(c["m"],c["n"],c["inner"])
    x=samples(shape,t,device)
    if op in ("gather","gather_nd","segment"):
        return indexed(c,x,device)
    if op=="prelu":
        return activation(c,x,device)
    if op in ("softmax","logsoftmax"):
        f=torch.softmax if op=="softmax" else torch.log_softmax
        y=f(x,dim=1,dtype=torch.float64).to(t)
        return dict(x=x),dict(y=y),{}
    assert op in ("layer","group","rms","fused_layer")
    return normal(c,x,device)


def compare(gold,test,dtype):
    a,b=BOUNDS[dtype]
    left,right=test.float(),gold.float()
    delta=(left-right).abs()
    peak=delta.amax()
    ratio=(delta/(a+b*right.abs())).amax()
    value,scale=float(peak),float(ratio)
    if not math.isfinite(scale) or not math.isfinite(value):
        return dict(ok=False,peak=None,fraction=None)
    return dict(ok=scale<=1,peak=value,fraction=scale)


def stride_failure(c):
    # The matrix kernel in #46535 unconditionally uses 16-byte vectors at
    # the start of each row. Do not issue a known misaligned vector access.
    return (c["pr"]==46535 and c["inner"]==1 and c["n"]>=100000 and
            c["m"]>1 and (c["n"]*(2 if c["t"]==H else 4))%16!=0)


def result(c,ys,gold,aux):
    if c["pr"]==40941 and c["mode"]==0:
        values,ix=ys["y"].sort(-1,descending=True)
        ys=dict(y=values,a=ys["a"].gather(1,ix))
    checks={}
    for slot,want in gold.items():
        got=ys[slot]
        assert got.shape==want.shape and got.dtype==want.dtype
        if slot=="y" and c["pr"]==65711:
            codes=aux["continuous"]
            peak=float((got.float()-codes).abs().amax())
            checks[slot]=dict(ok=peak<=.501,peak=peak,changed=int((got!=want).sum()))
        elif (not want.is_floating_point() or slot=="workspace" or
              c["op"] in ("segment","gather","gather_nd","prelu","topk")):
            ok=torch.equal(got,want)
            checks[slot]=dict(ok=ok,changed=0 if ok else int((got!=want).sum()))
        else:
            checks[slot]=compare(want,got,c["t"] if slot=="y" else "stats")
    if c["op"]=="softmax":
        t=ys["y"].float()
        denominator=torch.linalg.vector_norm(gold["y"].float())
        rms=float(torch.linalg.vector_norm(t-gold["y"].float())/denominator)
        mass=float((t.sum(dim=1)-1.).abs().amax())
        checks["y"].update(relative=rms if math.isfinite(rms) else None,
                           mass=mass if math.isfinite(mass) else None,
                           distribution=bool(max(mass,rms)<=.002 and math.isfinite(rms)))
    conventional=all(q["ok"] for q in checks.values())
    if "rstd" in aux:
        other=compare(aux["rstd"],ys["b"],"stats")
        checks["b"]=dict(checks["b"],inverse=other)
    valid=all(q["ok"] or (k=="b" and q.get("inverse",{}).get("ok",False)) for k,q in checks.items())
    return dict(valid=valid,conventional=conventional,checks=checks)
