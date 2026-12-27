"""Common shuffled inputs and order-statistic bounds, without matching distant blocks."""
from statistics import median

import numpy as np

from .ggml_report import elapsed
from .stats import data,lower_rank
from .suite_design import TOP,PHASES

MULT=156*2*2*2*2
RANK=lower_rank(31,MULT)


def limits(values):
    v=sorted(values)
    assert len(v)==31 and RANK>0 and v[0]>0
    return dict(lower=v[RANK-1],middle=v[15],upper=v[-RANK])


def contrast(base,requested):
    return dict(low=requested["lower"]/base["upper"],high=requested["upper"]/base["lower"],
                effect=requested["middle"]/base["middle"])


def table(folder,cases,records):
    fingerprints={(r["index"],r["run"]):r for r in records if r["pr"]==TOP}
    measurements={}
    for run in range(3):
        for v in data(folder/f"{TOP}-{run}.jsonl.gz"):
            if v["kind"]!="time":
                continue
            t=elapsed(v)
            x=np.divide(t["new"],t["old"])
            measurements[v["index"],v["phase"],run]=limits(x)
    assert len(cases)==156*2
    for k in cases:
        i,j=k["regular"],k["requested"]
        divisor=min(10,max(k["k"]//2,1))
        assert int(divisor>1)==k["duplicate"]
        out=dict(**k,divisor=divisor,ambiguous=int((k["width"]-k["k"])%divisor!=0),rank=RANK)
        for run in range(3):
            a,b=fingerprints[i,run],fingerprints[j,run]
            assert a["draw"]==b["draw"] and (a["digest"]!=b["digest"])==bool(k["duplicate"])
            out["separation"+str(run)]=abs(a["position"]-b["position"])
        if k["valid"]:
            values=[contrast(measurements[i,k["phase"],r],measurements[j,k["phase"],r]) for r in range(3)]
            for r,v in enumerate(values):
                out.update({name+str(r):t for name,t in v.items()})
            out["median"]=median(x["effect"] for x in values)
            out["increased"]=int(min(v["low"] for v in values[1:])>1.20)
            out["reduced"]=int(max(v["high"] for v in values[1:])<1/1.20)
            out["point"]=int(out["median"]>1.20 or out["median"]<1/1.20)
        yield out


def summaries(rows):
    for phase in PHASES:
        for group in ("identical","repeated","ambiguous","unique"):
            flags={"identical":lambda x:not x["duplicate"],"repeated":lambda x:x["duplicate"],
                   "ambiguous":lambda x:x["ambiguous"],"unique":lambda x:x["duplicate"] and not x["ambiguous"]}
            selected=[v for v in rows if v["phase"]==phase and flags[group](v)]
            items=[x for x in selected if x["valid"]]
            row=dict(phase=phase,subset=group,n=len(selected),valid=len(items))
            if items:
                vals=[v["median"] for v in items]
                row.update(median=median(vals),low=min(vals),high=max(vals),max_absolute=max(max(q,1/q) for q in vals))
                for k in ("increased","reduced","point","regular_harm","requested_harm"):
                    row[k]=sum(v[k] for v in items)
            yield row
