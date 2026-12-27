"""Inputs, mathematical references and forward-only bindings for LightLLM."""
from functools import partial
from types import SimpleNamespace as NS

import torch


def strided(x,s):
    if s==1:
        return x
    padded=torch.empty((*x.shape[:-1],s*x.shape[-1]),device=x.device,dtype=x.dtype)
    return padded[...,::s].copy_(x)


def make(p,q,device="cuda"):
    b=q["rows"]
    bf=torch.bfloat16
    i=torch.int32
    def normal(*dims,dtype=torch.float32):
        return torch.randn(dims,device=device,dtype=dtype)
    def integer(n,*dims,dtype=torch.long):
        return torch.randint(n,dims,device=device,dtype=dtype)
    def arange(n,dtype=i):
        return torch.arange(n,dtype=dtype,device=device)
    if p==1675:
        v=q["vocab"]
        base=normal(b,v,dtype=bf)
        bias=normal(b,v,dtype=bf)
        if q["scores"]=="tie":
            base[:,[3,-1]]=64
            bias[:,[3,-1]]=0
        elif q["scores"]=="hot":
            base[:,3]=64
        layout=q["layout"]
        if layout!="contiguous":
            # step zero, strided [V,B*steps] -> [B,V] view of the original buffer
            s=3 if layout=="bias2" else int(layout[1:])
            storage=torch.empty((v,b*s),device=device,dtype=bf)
            base=storage[:,::s].T.copy_(base)
        return base,strided(bias,2 if layout=="bias2" else 1)
    if p==1676:
        v=q["vocab"]
        x=normal(b,v)
        if q["scores"]=="tie":
            x[:,[3,-1]]=64
        elif q["scores"]=="mask":
            x[:,v//2:]=-float("inf")
        elif q["scores"]=="hot":
            x[:,3]=64
        return (x,)
    if p==1769:
        rows=arange(4*b)
        starts=rows[::4].contiguous()
        accepted=integer(4,b,dtype=i)+1
        if q["accepted"]!="uniform":
            accepted.fill_(1 if q["accepted"]=="first" else 4)
        # Same four-row support and field dtypes as the upstream test.
        return (starts,accepted,rows.long()+100,rows,rows+512,-rows,rows*2,rows.long()+2**42)
    if p==1846:
        e=q["experts"]
        x=normal(b,e)
        bias=normal(e,dtype=bf)*.025
        pattern=q["scores"]
        if pattern!="normal":
            # Top 17 strictly ordered, then induce a specific tie with one value change.
            x[:,17:]=x[:,17:].clamp(-3,3)-9
            x[:,:17]=4-arange(17).float()*.25
            bias[:17]=0
            if pattern=="all":
                x.zero_()
                bias.zero_()
            elif pattern!="unique":
                step={"half":2,"rare":32}.get(pattern,1)
                rank=int(pattern[3:]) if pattern.startswith("tie") else 8
                x[::step,rank]=x[::step,rank-1]
        return x,bias
    if p==1853:
        dtype=i if q["dtype"]=="int32" else torch.int64
        lengths=integer(131071,b,dtype=dtype)+1
        if q["lengths"]=="flat":
            lengths.fill_(4096)
        elif q["lengths"]=="skew":
            lengths.fill_(128)
            lengths[::32]=131071
        return (strided(lengths,q["stride"]),)
    assert p==1854
    t=q["steps"]
    h=normal(b,t,q["hidden"],dtype=bf)
    anchor=integer(65536,b)
    sampled=integer(65536,b,t)
    weight=normal(65536,q["embed"],dtype=bf)
    if q["ids"]=="one":
        anchor.fill_(17)
        sampled.fill_(17)
    elif q["ids"]=="hot":
        # Three of every four requests use just eight token IDs.
        for start in (0,1,2):
            anchor[start::4]%=8
            sampled[start::4]%=8
    return strided(h,q["stride"]),anchor,sampled,weight


def bind(p,q,args,ops):
    old,new=ops
    if p==1769:
        start,accepted,tokens,req,seq,delta,shared,node=args
        target=NS(b_req_idx=req,b_seq_len=seq,b_position_delta=delta,
                  b_shared_seq_len=shared,b_shared_radix_node_id=node)
        oldcall=partial(old,start,accepted,tokens,target,q["width"],NS(mask_token_id=99),q["rows"])
        newcall=partial(new,*args,q["width"],99)
    elif p==1854:
        h,a,s,w=args
        oldcall=partial(old,h,a,s,NS(markov_w1_weight_=NS(weight=w)))
        newcall=partial(new,*args)
    elif p==1846:
        call=(None,*args,q["k"],True,1,1,"sigmoid")
        oldcall=partial(old,*call)
        newcall=partial(new,*call)
    else:
        oldcall=partial(old,*args)
        newcall=partial(new,*args)
    return dict(old=oldcall,aa=oldcall,new=newcall)


def reference(p,q,args):
    # Return a tuple for every operator. Index checks use the original order.
    if p in (1675,1676):
        maxima,ids,probs=[],[],[]
        for block in range(0,q["rows"],16):
            x=args[0][block:block+16]
            if p==1675:
                x=x.float()+args[1][block:block+16].float()
            val=x.amax(-1)
            idx=(x==val[:,None]).int().argmax(-1)
            maxima.append(val)
            ids.append(idx)
            if p==1676:
                probs.append((val.double()-torch.logsumexp(x.double(),dim=-1)).float())
        return (torch.cat(maxima),torch.cat(ids)) if p==1675 else (torch.cat(ids),torch.cat(probs))
    if p==1769:
        width=q["width"]
        positions=torch.arange(q["rows"]*width,dtype=torch.int32,device=args[0].device)
        batch=positions//width
        offset=positions%width
        idx=(args[0][batch]+args[1][batch]-1).long()
        t=[x[idx] for x in args[2:]]
        t[0][offset!=0]=99
        t[2]+=offset+1
        return tuple(t)
    if p==1846:
        logits,bias=args
        raw=logits.double().sigmoid()
        scores=raw+bias.double()
        best=scores.sort(dim=1,descending=True).values[:,:q["k"]]
        return raw,scores,best
    if p==1853:
        seq,=args
        zero=seq.new_zeros(1,dtype=torch.int32)
        one=torch.ones_like(seq,dtype=torch.int32)
        return (one,torch.arange(seq.numel()+1,dtype=torch.int32,device=seq.device),seq,
                torch.cat((zero,seq.to(torch.long).cumsum(0).int())),seq-1)
    assert p==1854
    h,a,s,w=args
    ref=torch.empty((h.shape[0],h.shape[1],h.shape[2]+w.shape[1]),device=h.device,dtype=torch.float32)
    ref[:,:,:h.shape[2]]=h
    ref[:,0,h.shape[2]:]=w[a]
    ref[:,1:,h.shape[2]:]=w[s[:,:-1]]
    return (ref.flatten(0,1),)


def exact(x,y):
    return x.dtype==y.dtype and x.device==y.device and torch.equal(x,y)


def delta(x,y):
    return float((x.double()-y.double()).abs().max())


def check(p,q,args,outputs,ref):
    tests={}
    for arm,y in outputs.items():
        y=(y,) if torch.is_tensor(y) else y
        if p==1846:
            raw,scores,best=ref
            w,idx=y
            valid=(w.shape==idx.shape==best.shape and idx.dtype==torch.int64 and w.dtype==torch.float32
                   and bool(((idx>=0)&(idx<q["experts"])).all())
                   and bool((idx.sort(dim=1).values.diff(dim=1)>0).all()))
            if valid:
                observed=scores.gather(1,idx)
                weights=raw.gather(1,idx)
                weights/=weights.sum(dim=1,keepdim=True)
                err=delta(w,weights)
                score_err=delta(observed,best)
                agree=exact(idx,outputs["old"][1])
                valid=agree and err<=2e-6 and score_err<=2e-6
                tests[arm]=dict(valid=valid,ids=agree,weight_error=err,score_error=score_err)
            else:
                tests[arm]=dict(valid=False)
        elif p==1676:
            err=delta(y[1],ref[1])
            agree=exact(y[0],ref[0])
            valid=(agree and y[1].dtype==torch.float32 and y[1].shape==ref[1].shape
                   and torch.allclose(y[1],ref[1],atol=1e-5,rtol=1e-5))
            tests[arm]=dict(valid=valid,ids=agree,logprob_error=err)
        else:
            flags=[exact(x,z) for x,z in zip(y,ref,strict=True)]
            alias=p!=1853 or y[2] is args[0]
            tests[arm]=dict(valid=all(flags) and alias,exact=flags,alias=alias)
    return tests
