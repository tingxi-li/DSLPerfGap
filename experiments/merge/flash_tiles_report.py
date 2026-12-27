"""M2a. Compare median costs, including conservative differences of jumps."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean,median

import numpy as np

from .build import RESULTS
from .flash_tiles_check import parse
from .flash_tiles_design import ARM,COMPARE,PHASES,STEPS,verify
from .graph_report import ROOT,by
from .stats import bound,pair,write_csv

N=238
RATIO_TESTS=N*len(PHASES)*2*len(COMPARE)
TIME_TESTS=N*len(PHASES)*2*len(ARM)*2


def single(v,tests=TIME_TESTS):
    u=np.asarray(v)
    assert np.isfinite(u).all() and (u>0).all()
    return median(u),bound(u,tests),-bound(-u,tests)


def subtract(x,y):
    return x[0]-y[0],x[1]-y[2],x[2]-y[1]


def effects(r,t,valid):
    out=[]
    index={}
    for (i,phase),s in t.items():
        noises=pair(s["old"],s["aa"])
        for k,a in s.items():
            if valid[i,k]:
                index[i,phase,k]=single(a)
        for x,y in COMPARE:
            ok=valid[i,x] and valid[i,y] and valid[i,"old"] and valid[i,"aa"]
            test=dict(index=i,run=r,phase=phase,start=x,end=y,valid=int(ok))
            if ok:
                a,b=[np.array(s[v]) for v in (x,y)]
                test.update(pair(a,b))
                test.update(aa=noises["ratio"],aa_us=noises["delta"],stable=int(
                    1/1.05<=noises["ratio"]<=1.05 or abs(noises["delta"])<2),
                    strict_lo=bound(b/a,RATIO_TESTS),strict_gain=bound(a/b,RATIO_TESTS))
            out.append(test)
    return out,index


def combine(runs,plan):
    for (i,phase,x,y),parts in sorted(by(runs,("index","phase","start","end")).items()):
        a,b,c=sorted(parts,key=lambda t:t["run"])
        assert [u["run"] for u in (a,b,c)]==[0,1,2]
        valid=all(u["valid"] for u in parts)
        t=dict(**plan[i],phase=phase,start=x,end=y,valid=int(valid))
        if valid:
            t.update(lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),
                     delta_lo=min(b["delta_lo"],c["delta_lo"]),delta_hi=max(b["delta_hi"],c["delta_hi"]),
                     stable=min(b["stable"],c["stable"]),strict_lo=min(b["strict_lo"],c["strict_lo"]),
                     strict_gain=min(b["strict_gain"],c["strict_gain"]))
            for key in ("ratio","delta","old_us","new_us","aa"):
                t[key]=mean([b[key],c[key]])
                for y1 in (a,b,c):
                    t[key+str(y1["run"])]=y1[key]
            t.update(harm=int(t["lower"]>1.20),gain=int(t["upper"]<1/1.10),
                     plus2=int(t["lower"]>1.20 and t["delta_lo"]>2),
                     robust=int(t["stable"] and t["strict_lo"]>1.20 and t["delta_lo"]>2),
                     repeat_gain=int(t["stable"] and t["strict_gain"]>1.10 and t["delta_hi"]< -2))
        yield t


def edges(plan,times):
    for dims,g in by(plan,("family","past","causal","mode","stage")).items():
        menu={q["q"]:q["index"] for q in g}
        assert len(menu)==len(g)
        for q,u in STEPS:
            if q not in menu or u not in menu:
                continue
            for phase in PHASES:
                for x,y in COMPARE:
                    a,b=menu[q],menu[u]
                    get=lambda t,i,k:t.get((i,phase,k))
                    ok=all(get(t,i,k) for t in times for i in (a,b) for k in (x,y))
                    row=dict(zip(("family","past","causal","mode","stage"),dims))
                    row.update(a=a,b=b,left=q,right=u,phase=phase,start=x,end=y,valid=int(ok))
                    if ok:
                        def differences(t):
                            step=lambda k:subtract(get(t,b,k),get(t,a,k))
                            left,right=step(x),step(y)
                            return left,right,subtract(left,right)
                        v0,v1,v2=[differences(t) for t in times]
                        for j,key in enumerate(("jump_start","jump_end","excess")):
                            low=min(v1[j][1],v2[j][1])
                            high=max(v1[j][2],v2[j][2])
                            row.update({key:mean([v1[j][0],v2[j][0]]),key+"_lo":low,key+"_hi":high,
                                        key+"0":v0[j][0],key+"1":v1[j][0],key+"2":v2[j][0]})
                        row["direction"]="above" if row["excess_lo"]>0 else "below" if row["excess_hi"]<0 else "unresolved"
                    yield row


def main(folder=RESULTS/"flash_tiles",dest=ROOT):
    plans=verify()
    coverage,checks,runs,times=[],[],[],[]
    for r in range(3):
        observed,compiled,t=parse(folder/f"tiles-{r}.jsonl.gz",r)
        valid={(z["index"],z["arm"]):z["valid"] for z in compiled}
        q,d=effects(r,t,valid)
        coverage.extend(observed)
        checks.extend(compiled)
        runs.extend(q)
        times.append(d)
    summary=list(combine(runs,plans))
    adjacent=list(edges(plans,times))
    assert len({v["pool"] for v in coverage})==9
    assert len(summary)==len(plans)*len(PHASES)*len(COMPARE)
    for k,v in (("draws",coverage),("checks",checks),("runs",runs),("summary",summary),("steps",adjacent)):
        write_csv(dest/f"flash_tiles_{k}.csv",v)
        print(k,len(v),sum(not t.get("valid",1) for t in v))


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--smoke",type=Path)
    args=arg.parse_args()
    if args.smoke:
        z,h,t=parse(args.smoke/"tiles-0.jsonl.gz",0,True)
        print("Smoke",len(z),len(h),sum(not v["valid"] for v in h))
        assert not t
    else:
        main()
