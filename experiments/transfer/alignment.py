"""Descriptive join of historical endpoints to controlled schedules on the same inputs.

This analysis was added after the two primary tests. It reuses existing
simultaneous bounds and does not turn observed associations into predictions.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .design import CASES, SCOPES, WIDTH, RESULTS, pairs, read, spec, write
from .effects import GAIN, LOSS
from .layout import unpack
from .records import TABLES, files, identity, raw


def lane_details():
    # A warp of 32 equal-row slots can visit every lane at least once
    # while the final loop iteration has only one lane with a useful unit.
    # Infer the distribution from visits in the separate measurement.
    for k in WIDTH:
        for r in (1,2):
            for v in files(raw(k,r,RESULTS/"raw")):
                if v["kind"]!="trace" or v["arm"] not in ("w32","w4","w1","p4","p1"):
                    continue
                arm=v["arm"]
                t=spec(k)[v["index"]]
                obs=unpack(v["raw"])[512:].reshape(-1,32)
                busy=obs[obs.sum(1)>0]
                counted=int(busy.sum())
                rounds=int(busy.max(1).sum())
                assert counted==t["m"]*t["length"]
                per_warp=32 if arm[0]=="p" else int(arm[1:])
                w=int(arm[1:])
                assert rounds==t["m"]*per_warp//32*((t["length"]+w-1)//w)
                yield dict(**t,process=r,arm=arm,busy_warps=len(busy),observed_visits=counted,
                           max_visits_summed=rounds,entry=np.count_nonzero(busy)/busy.size,
                           fill=counted/(32*rounds),blocks=int(v["blocks"]),sms=int(v["sms"]))


def intersection(base):
    effects={(z["case"],z["scope"],z["key"],z["metric"],z["unit"]):z
             for z in read(base/"effects.csv") if z["at"]=="setting"}
    graph={(z["case"],z["index"],z["arm"]):z for z in read(base/"launches.csv") if z["process"]=="1"}
    for v in read(base/"settings.csv"):
        k,i,s=v["case"],v["index"],v["scope"]
        config=spec(k)[int(i)]
        row=dict(**identity(k),index=i,scope=s,m=config["m"],length=config["length"],extent=config["extent"],
                 panel=config["panel"],primary=int(int(i) in (pairs(k)[0]["a"],pairs(k)[0]["b"])))
        assert v["valid"]=="1"
        def decide(name):
            z=effects[k,s,i,name,"ratio"]
            d=effects[k,s,i,name,"delta_us"]
            lo,hi=float(z["joint_lo"]),float(z["joint_hi"])
            label="gain" if hi<GAIN else ("loss" if lo>LOSS else ("parity" if lo>=GAIN and hi<=1.10 else "other"))
            assert label==v[name+"_state"]
            floor=label if (label=="gain" and float(d["joint_hi"])<-2 or
                            label=="loss" and float(d["joint_lo"])>2) else "outside"
            return label,floor

        native,practical=decide("new/base")
        row.update(ratio=v["new/base"],lo=v["new/base_lo"],hi=v["new/base_hi"],delta=v["new/base_delta_us"],
                   native=native,native2=practical)
        if k in WIDTH:
            after=graph[k,i,"new"]
            wide=graph[k,i,"always"]
            fired=after["entry"]==wide["entry"]
            assert fired==(k not in ("scx","ggml") or k=="scx" and int(v["length"])>=9
                           or k=="ggml" and int(v["length"])>=32)
            w=decide("w32/w1")
            narrow=decide("w4/w32")
            row.update(uses_warp=int(fired),w32_vs_w1=v["w32/w1"],w4_vs_w32=v["w4/w32"],
                       wide_loss=int(w[0]=="loss"),narrow_gain=int(narrow[0]=="gain"),
                       both=int(w[0]=="loss" and narrow[0]=="gain"),
                       both2=int(w[1]=="loss" and narrow[1]=="gain"))
        yield row


def within(rows):
    for k in CASES:
        for mode in (*SCOPES,"both"):
            for practical in [False,True]:
                name="native2" if practical else "native"
                items=[v for v in rows if v["case"]==k and (mode=="both" or v["scope"]==mode)]
                def ids(state):
                    return [i for i in range(len(spec(k))) if all(v[name]==state for v in items if int(v["index"])==i)]
                fast,slow=ids("gain"),ids("loss")
                matched={t["m"] for t in spec(k) if t["index"] in fast}&{t["m"] for t in spec(k) if t["index"] in slow}
                yield dict(**identity(k),scope=mode,absolute=2 if practical else 0,settings=len(spec(k)),
                           gains=len(fast),losses=len(slow),reversal=int(bool(fast and slow)),
                           same_m_reversal=" ".join(map(str,sorted(matched))),
                           fast_ids=" ".join(map(str,fast)),slow_ids=" ".join(map(str,slow)))


def fractions(rows):
    for s in SCOPES:
        for practical in (0,2):
            for label in ["gain","loss","other"]:
                def keep(t):
                    state=t["native2" if practical else "native"]
                    return state==label if label!="other" else state not in {"gain","loss"}
                panel=[v for v in rows if v["case"] in WIDTH and v["scope"]==s and keep(v)]
                for g,subset in {
                      "all":panel, "same_m":[v for v in panel if v["m"]==131072],
                      "secondary":[v for v in panel if not v["primary"]],
                      "fresh":[v for v in panel if v["fresh"]],
                      "warp":[v for v in panel if v["uses_warp"]],
                      "thread":[v for v in panel if not v["uses_warp"]],
                      **{k:[v for v in panel if v["case"]==k] for k in WIDTH},
                      **{"omit_"+k:[v for v in panel if v["case"]!=k] for k in WIDTH}}.items():
                    for signal in (("both2",) if practical else ("both","wide_loss","narrow_gain")):
                        numer=Counter(v["case"] for v in subset if v[signal])
                        denom=Counter(v["case"] for v in subset)
                        yield dict(scope=s,absolute=practical,endpoint=label,subset=g,pattern=signal,
                                   n=len(subset),matches=sum(numer.values()),changes=len(denom),
                                   with_match=len(numer),per_pr=mean(numer[k]/denom[k] for k in denom) if denom else "")


def build(base):
    shapes=list(intersection(base))
    assert len(shapes)==342
    write(base/"alignment.csv",shapes)
    write(base/"grid.csv",within(shapes))
    write(base/"agreement.csv",fractions(shapes))
    write(base/"visits.csv",sorted(lane_details(),key=lambda z:(z["case"],z["index"],z["process"],z["arm"])))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=TABLES)
    build(ap.parse_args().out)
