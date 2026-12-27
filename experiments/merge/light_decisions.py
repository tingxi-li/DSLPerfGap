"""Preregistered comparison rules for the LightLLM panel. Times in microseconds per call."""
from fractions import Fraction
from math import prod,log,exp,comb,isfinite
from statistics import median

LIMIT=408*3*2*2*2*2  # inputs, clocks, confirmations, matched controls, tails, ratio or gap
RANK=4
assert sum(comb(31,k) for k in range(RANK))*LIMIT*20<=2**31
assert sum(comb(31,k) for k in range(RANK+1))*LIMIT*20>2**31
ARMS=("old","aa","new")
REF=ARMS[:2]


def enough(values):
    """Use exact integer ticks at recorded precision for thresholds."""
    assert len(values)==31 and all(isfinite(x) and x>0 for x in values)
    ticks=[round(v*1000000) for v in values]
    assert all(u/1e6==v for u,v in zip(ticks,values,strict=True))
    return ticks


def pair(x,y,pack):
    ratios=sorted(Fraction(b,a) for a,b in zip(x,y,strict=True))
    step=pack*1000000
    gaps=sorted((b-a)/step for a,b in zip(x,y,strict=True))
    r=ratios[15]
    return dict(before=median(x)/step,after=median(y)/step,ratio=float(r),delta=gaps[15],
                num=r.numerator,den=r.denominator,lo=float(ratios[10]),hi=float(ratios[20]),
                low=float(ratios[RANK-1]),high=float(ratios[-RANK]),
                dlo=gaps[10],dhi=gaps[20],dlow=gaps[RANK-1],dhigh=gaps[-RANK])



def measure(t):
    raw={a:enough(t["samples"][a]) for a in ARMS}
    n=t.get("pack",1)
    c=pair(raw["old"],raw["aa"],n)
    result=dict(control_ratio=c["ratio"],control_delta=c["delta"],
                stable=int(20/21<=c["ratio"]<=1.05 or abs(c["delta"])<2))
    for arm in REF:
        result.update({arm+"_"+k:v for k,v in pair(raw[arm],raw["new"],n).items()})
    return result


def estimate(one,two):
    """Gate a collection of old and new medians given as exact integer or decimal values."""
    ratios=[Fraction(v)/Fraction(u) for u,v in zip(one,two,strict=True)]
    assert ratios and min(ratios)>0
    return dict(speed=exp(-sum(log(r) for r in ratios)/len(ratios)),worst=float(max(ratios)),
                passed=int(prod(ratios)<=Fraction(10,11)**len(ratios) and max(ratios)<=Fraction(6,5)))


def panel(rows,ref):
    if not all(x["valid"] for x in rows):
        return dict(speed="",worst="",passed=0)
    return estimate([x[ref+"_den"] for x in rows],[x[ref+"_num"] for x in rows])


def outcome(rows):
    initial,first,last=rows
    assert [x["run"] for x in rows]==[0,1,2]
    valid=all(x["valid"] for x in rows)
    stable=valid and first["stable"] and last["stable"]
    t=dict(valid=int(valid),stable=int(stable),cost=initial["cost"],
           alarm=int(initial["valid"] and initial["old_ratio"]>1.2),
           status="invalid" if not valid else "unstable" if not stable else "open",
           loss=0,gain=0,plus2=0,joint_loss=0,joint_gain=0,joint_plus2=0)
    for obs in rows:
        if obs["valid"]:
            r=obs["run"]
            t.update({f"ratio{r}":obs["old_ratio"],f"delta{r}":obs["old_delta"],f"aa{r}":obs["control_ratio"]})
    if valid:
        for key in ("before","after","ratio","delta"):
            t[key]=median(x["old_"+key] for x in rows)
        for k,func in (("lo",min),("hi",max),("dlo",min),("dhi",max),
                       ("low",min),("high",max),("dlow",min),("dhigh",max)):
            t[k]=func(x[ref+"_"+k] for x in (first,last) for ref in REF)
        if stable:
            for name,a,b in (("","lo","hi"),("joint_","low","high")):
                t[name+"loss"]=int(t[a]>1.2)
                t[name+"gain"]=int(t[b]<10/11)
                t[name+"plus2"]=int(t[name+"loss"] and t["d"+a]>2)
            t["status"]=("loss" if t["loss"] else "gain" if t["gain"] else
                         "inside" if t["lo"]>10/11 and t["hi"]<1.10 else "open")
    t["located"]=t["loss"]*t["alarm"]
    return t


def author(x):
    samples=x["samples"]
    n=len(samples["old"])
    assert n==len(samples["new"]) and n in (11,14)
    def agg(y):
        return median(y) if n==11 else (median(y[:7])+median(y[7:]))/2
    old,new=map(agg,(samples["old"],samples["new"]))
    return dict(author_old=old,author_new=new,author_speed=old/new)
