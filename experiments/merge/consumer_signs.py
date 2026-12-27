"""Exact paired-block sign tails for the conditional all-input model sensitivity."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,isfinite
from statistics import median

DIRECTIONS=("loss","gain")
ALPHA=F(1,20*2*624)


@lru_cache(maxsize=None)
def tail(n,s):
    assert n>0 and 0<=s<=n
    return F(sum(comb(n,i) for i in range(s,n+1)),2**n)


@lru_cache(maxsize=None)
def required(n):
    return next((r for r in range(1,n+1) if tail(n,r)<=ALPHA),n+1)


def ticks(x):
    out=[round(v*1_000_000) for v in x]
    assert all(isfinite(v) and w>0 and v==w/1_000_000 for v,w in zip(x,out,strict=True))
    return out


def paired(a,b):
    old=ticks(a)
    new=ticks(b)
    assert len(old)%2==1
    pairs=list(zip(old,new,strict=True))
    n=len(pairs)
    count=dict(loss=sum(100*y>101*x for x,y in pairs),gain=sum(100*y<99*x for x,y in pairs))
    r=median(F(y,x) for x,y in pairs)
    assert (r>F(101,100))==(count["loss"]>n//2)
    assert (r<F(99,100))==(count["gain"]>n//2)
    q=dict(n=n,need=required(n),middle=float(r),num=r.numerator,den=r.denominator)
    for key,s in count.items():
        q[key]=s
        q[key+"_tail"]=float(tail(n,s))
    return q


def classify(action,obs):
    assert action in ("invalid","unstable","unresolved","bounded",*DIRECTIONS)
    s={}
    for k in DIRECTIONS:
        hit=action==k
        if hit:
            assert obs
        prefix=bool(obs) and all(q[k]>q["n"]//2 for q in obs)
        p=max((tail(q["n"],q[k]) for q in obs),default=None)
        s[k+"_p"]=float(p) if p is not None else ""
        s[k+"_all_medians"]=int(hit and prefix)
        s[k+"_uniform"]=int(hit and p<=ALPHA)
        s[k+"_every_block"]=int(hit and all(q[k]==q["n"] for q in obs))
        if hit:
            if not prefix:
                reason="median"
            elif p>ALPHA:
                reason="signs"
            else:
                reason="consistent"
            s["reason"]=reason
            bad=min(obs,key=lambda x:(x[k]-x["need"],x["run"],x["request"],x["base"]))
            s.update(worst_run=bad["run"],worst_request=bad["request"],worst_base=bad["base"],
                     worst_signs=bad[k],min_required=bad["need"])
    if action not in DIRECTIONS:
        s["reason"]="no_claim"
    return s
