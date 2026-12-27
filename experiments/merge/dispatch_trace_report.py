"""R. Request-level cumulative times, explicit memory boundary and 2 × 2 interventions."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from .build import RESULTS
from .dispatch_trace_check import parse,preflight
from .dispatch_trace_design import ARMS,FAMILIES,PHASES,SWEEPS,design
from .graph_report import ROOT,by
from .stats import bound,data,write_csv


def running_effect(initial,steps):
    values=initial+np.cumsum(steps,axis=1)
    path=np.median(values,axis=0)
    assert len(steps)==SWEEPS and len(path)>0
    signflip=(path>0) if initial<0 else (path<0)
    pivots=np.flatnonzero(signflip)
    first=1+int(pivots[0]) if len(pivots) else None
    back=np.flatnonzero(~signflip)
    final=(1+int(back[-1])+1 if len(back) else 1) if signflip[-1] else None
    return dict(first_flip=first if initial else None,sustained_flip=final if initial else None,
                cumulative_end=float(path[-1]),cumulative_min=float(path.min()),cumulative_max=float(path.max()))


def trajectories(folder,k,r):
    raw=data(folder/f"{k}-{r}.jsonl.gz")
    for (j,),group in by([t for t in raw if t["kind"]=="time"],("request",)).items():
        first=[z for z in group if z["phase"]=="prefill"]
        later=[z for z in group if z["phase"]=="decode"]
        if len(first)!=1 or len(later)!=SWEEPS:
            continue
        oldfirst=median(first[0]["samples"]["old"])
        for arm in ARMS:
            diff=median(first[0]["samples"][arm])-oldfirst
            steps=np.array([np.array(t["samples"][arm])-t["samples"]["old"] for t in later])
            yield (k,r,j,arm),running_effect(diff,steps)


def summarize(q,times,allocation,trajectory,valid):
    by_phase=by(times,("phase",))
    for k in ARMS:
        row=dict(**q,arm=k,valid=int(valid))
        for ph in PHASES:
            for attr in ("requested_peak","allocated_peak","requested_kept","requested_temporary"):
                for label in (k,"old"):
                    values=[t[attr] for t in allocation if t["arm"]==label and t["phase"]==ph]
                    assert len(values)==2
                    if label==k:
                        row[ph+"_"+attr]=max(values)
                        row[ph+"_"+attr+"_spread"]=max(values)-min(values)
                    else:
                        row[ph+"_"+attr+"_old"]=max(values)
                row.setdefault(ph+"_"+attr+"_old",row[ph+"_"+attr])
            for attr in ("requested_peak","allocated_peak"):
                key=ph+"_"+attr
                row[key+"_ratio"]=row[key]/row[key+"_old"]
            if not valid:
                continue
            part=[t for t in by_phase[ph,] if t["arm"]==k]
            assert len(part)==(1 if ph=="prefill" else SWEEPS) and all(t["valid"] for t in part)
            old=median(t["old_us"] for t in part)
            us=median(t["us"] for t in part)
            row.update({ph+"_us":us,ph+"_old_us":old,ph+"_delta":us-old,ph+"_ratio":us/old,
                        ph+"_sweeps_slower":sum(v["ratio"]>1 for v in part)})
        if valid:
            a,b=(row["prefill_"+v]+row["decode_"+v] for v in ("old_us","us"))
            row.update(total_old_us=a,total_us=b,total_ratio=b/a,total_delta=b-a,
                       prefill_old_share=row["prefill_old_us"]/a,
                       per_decode_delta=row["decode_delta"]/q["decode"],
                       reversal=int(row["prefill_delta"]*(b-a)<0),
                       loss=int(row["prefill_delta"]<0 and a<b),
                       **trajectory[q["model"],q["run"],q["request"],k])
        yield row


def mechanisms(items):
    for (k,r,j),rows in sorted(by(items,("model","run","request")).items()):
        z={t["arm"]:t for t in rows}
        assert set(z)==set(ARMS)
        if not all(t["valid"] for t in rows):
            continue
        for phase in ("prefill","decode","total"):
            def arm(a):
                return z[a][phase+"_us"]
            full,no,narrow,both=map(arm,("new","no_sort","narrow","both"))
            yield dict(model=k,run=r,request=j,phase=phase,experts=z["new"]["experts"],
                       domain=z["new"]["domain"],split=z["new"]["split"],
                       old=arm("old"),new=full,aa=arm("aa"),no_sort=no,narrow=narrow,both=both,
                       no_sort_ratio=no/full,narrow_ratio=narrow/full,both_ratio=both/full,
                       interaction_us=both-no-narrow+full,
                       disable_reverses=int(no<arm("old")<full),narrow_reverses=int(narrow<arm("old")<full))


def rates(items):
    for (k,part,arm),rows in sorted(by(items,("model","split","arm")).items()):
        assert len(rows)==len({z["prompt"] for z in rows})==(6 if part=="calib" else 12)
        for ph in ("prefill","decode","total"):
            eligible=[t for t in rows if t["valid"]]
            tag=dict(model=k,split=part,arm=arm,phase=ph,n=len(rows),valid=len(eligible))
            if len(eligible)==len(rows):
                ratios=np.array([t[ph+"_ratio"] for t in rows])
                delta=np.array([t[ph+"_delta"] for t in rows])
                tag.update(ratio=median(ratios),lower=bound(ratios,2),upper=-bound(-ratios,2),
                           slower=int(sum(ratios>1)),harm=int(sum(ratios>1.20)),gain=int(sum(ratios<1/1.1)),
                           delta=median(delta),absolute_min=min(delta),absolute_max=max(delta),
                           reversal=sum(t["reversal"] for t in rows),loss=sum(t["loss"] for t in rows))
                if ph=="decode":
                    tag["all_sweeps"]=sum(t["decode_sweeps_slower"]==SWEEPS for t in rows)
                if ph in PHASES:
                    for attr in ("allocated_peak","requested_peak"):
                        name=ph+"_"+attr
                        tag.update({attr:median(t[name] for t in rows),attr+"_old":median(t[name+"_old"] for t in rows),
                                    attr+"_ratio":median(t[name+"_ratio"] for t in rows)})
            yield tag


def main(root=RESULTS,dest=ROOT):
    mem,checks,trace,times=[],[],[],[]
    paths={}
    jobs=[]
    folder=root/"dispatch_trace"
    for k in FAMILIES:
        for r in range(3):
            times.extend(parse(folder,k,r,mem,checks,trace))
            paths.update(trajectories(folder,k,r))
            jobs.extend(design(k,r))
    assert len(jobs)==72 and len({q["prompt"] for q in jobs})==18
    assert len(mem)==len(checks)==72*2*12 and len(trace)==72*2*6
    allocations,samples,tests=[by(col,("model","run","request")) for col in (mem,times,checks)]
    cells=[]
    for q in jobs:
        key=q["model"],q["run"],q["request"]
        valid=all(t["valid"] for t in tests[key]) and all(t["valid"] for t in samples[key])
        cells.extend(summarize(q,samples[key],allocations[key],paths,valid))
    totals=list(rates(cells))
    for name,rows in dict(memory=mem,checks=checks,trace=trace,times=times,requests=cells,
                          mechanisms=list(mechanisms(cells)),summary=totals).items():
        write_csv(dest/f"dispatch_trace_{name}.csv",rows)
    print("R",len(cells),"request arms",sum(not t["valid"] for t in cells),"invalid")
    for z in totals:
        if z["split"]=="holdout" and z["arm"]=="new":
            print(z["model"],z["phase"],z["valid"],z.get("ratio"),z.get("allocated_peak_ratio"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",nargs="+",choices=FAMILIES)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or FAMILIES)
    else:
        main()
