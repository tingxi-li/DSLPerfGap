"""Separate same-target carryover from the measured effect of the PR."""
from collections import defaultdict
from statistics import mean,median

import numpy as np

from .predecessor_design import BLOCKS,BODY,NATURAL,TARGETS,ident
from .stats import bound,pair

RECORDS=391
# Separate simultaneous families, both tails, two quantities and two confirmation processes.
FAMILY=RECORDS*len(TARGETS)*2*2*2
SHIFT_KEYS=("two_old","two_new","self","opposite")
SHIFT_FAMILY=RECORDS*len(SHIFT_KEYS)*2*2*2
FORCED=("after_old","after_new","self","opposite","balanced")
REGIMES=("original",*NATURAL,*FORCED)
SIDE={"old":("old","aa"),"new":("new","bb")}


def precursors(raw):
    """Describe naturally occurring transitions. Omit the first timed interval only."""
    previous=None
    table=defaultdict(list)
    for j,row in enumerate(raw["order"]):
        for key in row:
            if isinstance(key,list):
                pred,k=key
                assert not pred
            else:
                k=key
            curr=BODY.get(k,"control")
            if previous is not None:
                table[curr,previous].append(raw["samples"][k][j])
            previous=curr
    assert sum(map(len,table.values()))==len(raw["samples"])*BLOCKS-1
    for (target,pred),items in sorted(table.items()):
        yield dict(target=target,previous=pred,same=int(target==pred),n=len(items),
                   us=median(items),average=mean(items),minimum=min(items),maximum=max(items))


def targets(raw,regime):
    """Keep separate blocks intact, with an equal old/new exposure in balanced."""
    values={k:np.asarray(v,dtype=float) for k,v in raw["samples"].items()}
    if regime not in FORCED:
        return values
    def prior(k):
        if regime=="self":
            return BODY[k]
        if regime=="opposite":
            return "new" if BODY[k]=="old" else "old"
        return regime.removeprefix("after_")
    if regime=="balanced":
        return {k:(values[ident("old",k)]+values[ident("new",k)])/2 for k in TARGETS}
    return {k:values[ident(prior(k),k)] for k in TARGETS}


def estimates(x,y,family):
    ratio=y/x
    delta=y-x
    return dict(**pair(x,y),sim_lo=bound(ratio,family),sim_hi=-bound(-ratio,family),
                sim_delta_lo=bound(delta,family),sim_delta_hi=-bound(-delta,family))


def effect(raw,regime,family=SHIFT_FAMILY):
    z=targets(raw,regime)
    a=estimates(z["old"],z["new"],family)
    checked=[]
    for side,(x,y) in SIDE.items():
        if y in z:
            noise=pair(z[x],z[y])
            stable=int(1/1.05<=noise["ratio"]<=1.05 or abs(noise["delta"])<2)
            checked.append(stable)
            a.update({y:noise["ratio"],y+"_delta":noise["delta"],y+"_alarm":int(noise["ratio"]>1.20),
                      y+"_stable":stable})
    a["controls"]=len(checked)
    a["stable"]=min(checked) if checked else None
    return a


def runs(tags,records,family=SHIFT_FAMILY):
    for ph in REGIMES:
        base="assigned" if ph in FORCED else ph
        row=dict(**tags,phase=ph,valid=int(base in records))
        if row["valid"]:
            row.update(effect(records[base],ph,family))
        yield row


def intervened(tags,records,family=FAMILY):
    for k in TARGETS:
        row=dict(**tags,target=k,side=BODY[k],valid=int("assigned" in records))
        if row["valid"]:
            sample=records["assigned"]["samples"]
            x,y=[np.asarray(sample[ident(p,k)],dtype=float) for p in ("old","new")]
            row.update(estimates(x,y,family))
        yield row


def collect(group,fields):
    allowed=[q for q in group if q["valid"]]
    out=dict(valid=int(len(group)==len(allowed)))
    if not out["valid"]:
        return out
    a,b,c=sorted(group,key=lambda t:t["run"])
    assert [v["run"] for v in (a,b,c)]==[0,1,2]
    for k in ("old_us","new_us","ratio","delta"):
        out[k]=mean([b[k],c[k]])
        for z in (a,b,c):
            out[k+str(z["run"])]=z[k]
    for tag in ("","delta_","sim_","sim_delta_"):
        out[tag+"lo"]=min(b[tag+"lo"],c[tag+"lo"])
        out[tag+"hi"]=max(b[tag+"hi"],c[tag+"hi"])
    if fields=="pair":
        out.update(controls=a["controls"],alarm=int(a["ratio"]>1.20),
                   admitted=int(1/a["ratio"]>=1.10),repeat=int(all(1/v["ratio"]>=1.10 for v in group)),
                   harmed=int(out["lo"]>1.20),gain=int(out["hi"]<1/1.10),
                   plus2=int(out["lo"]>1.20 and out["delta_lo"]>2))
        if a["controls"]:
            out["stable"]=min(b["stable"],c["stable"])
        for tag in ("aa","bb"):
            if tag in a:
                out.update({tag+"_worst":max(abs(t[tag]-1) for t in (b,c)),
                            tag+"_stable":min(b[tag+"_stable"],c[tag+"_stable"]),
                            tag+"_alarm":a[tag+"_alarm"]})
        assert not out["gain"] or not out["harmed"]
    else:
        assert fields=="target"
        out["direction"]=sense(out["sim_lo"],out["sim_hi"])
        out["material"]=material(out["direction"],out["sim_delta_lo"],out["sim_delta_hi"])
    return out


def sense(lo,hi):
    assert 0<lo<=hi
    return 1 if lo>1.10 else -1 if hi<1/1.10 else 0


def material(sign,low,high):
    return int(sign>0 and low>2 or sign<0 and high< -2)


def combine(group):
    a,b=sorted(group,key=lambda z:z["target"])
    assert {a["target"],b["target"]}==set(SIDE[a["side"]]) and a["side"]==b["side"]
    z={"valid":int(a["valid"] and b["valid"])}
    if z["valid"]:
        z.update({k:mean([a[k],b[k]]) for k in ("old_us","new_us","ratio","delta")})
        z.update(lo=min(a["sim_lo"],b["sim_lo"]),hi=max(a["sim_hi"],b["sim_hi"]),
                 delta_lo=min(a["sim_delta_lo"],b["sim_delta_lo"]),
                 delta_hi=max(a["sim_delta_hi"],b["sim_delta_hi"]))
        z["direction"]=sense(z["lo"],z["hi"])
        z["material"]=material(z["direction"],z["delta_lo"],z["delta_hi"])
        assert not z["direction"] or z["direction"]==a["direction"]==b["direction"]
        assert not z["material"] or a["material"] and b["material"]
    return z


def shift(a,b):
    """Conservative comparison without pairing trials from different schedules."""
    z=dict(valid=int(a["valid"] and b["valid"]))
    if z["valid"]:
        z.update(factor=b["ratio"]/a["ratio"],lo=b["sim_lo"]/a["sim_hi"],hi=b["sim_hi"]/a["sim_lo"],
                 delta=b["delta"]-a["delta"],delta_lo=b["sim_delta_lo"]-a["sim_delta_hi"],
                 delta_hi=b["sim_delta_hi"]-a["sim_delta_lo"])
        z["direction"]=sense(z["lo"],z["hi"])
        z["material"]=material(z["direction"],z["delta_lo"],z["delta_hi"])
        for k in ("harmed","gain","alarm","plus2"):
            z[k+"_change"]=int(a[k]!=b[k])
        z["reversal"]=int((a["gain"] and b["harmed"]) or (b["gain"] and a["harmed"]))
        z["stable"]=int(a["stable"] and b["stable"])
    return z
