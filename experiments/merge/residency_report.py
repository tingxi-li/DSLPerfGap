"""Offline checks of identical parameters and reservations around one occupancy cutoff."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean,median
import re

from .bias_check import check_time
from .bounds_build import validate as libraries
from .bounds_nodes import machine
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .residency_design import ARMS,CONTRAST,GROUPS,PREP,check,schedule,seed
from .residency_nodes import check_device,validate
from .stats import data,lower_rank,pair,write_csv

FAMILY=288*2*2*8*2*3
RANK=lower_rank(31,FAMILY)


def validate_outputs(row,phase):
    assert row["kind"]=="valid" and row["phase"]==phase
    assert row["details"].keys()==row["equal"].keys()==ARMS.keys() and all(row["equal"].values())
    fields=("ok","safe","bounds","distinct","lookup","values")
    for t in row["details"].values():
        assert all(t[q] for q in fields) and (not row["ordered"] or t["ordered"])


def parse(folder,group,r,root=RESULTS):
    raw=data(folder/f"{group}-{r}.jsonl.gz")
    env,h=raw[:2]
    assert env["seed"]==seed(group,r)
    assert h["kind"]=="panel" and h["group"]==group and h["run"]==r and h["smoke"]==(r==3)
    assert h["builds"]==libraries(root) and h["codes"]==read(root/"bounds_machine.csv")
    lut=machine(h["codes"])
    check_device(h["device"])
    d=h["cutoff"]
    assert h["meta"]["dynamic"]==d and h["meta"]["active"]==4
    assert h["meta"]["identical"] and h["meta"]["threads"]==512
    assert h["flat"]==raw[-2]["flat"] and raw[-2]["count"]==72 and raw[-2]["kind"]=="complete"
    body=iter(raw[2:-2])
    ids={}
    for j,c in enumerate(schedule(group,r)):
        block=[next(body) for _ in range(4 if r==3 else 8)]
        for t in block:
            assert (t["pos"],t["run"],t["index"],t["group"])==(j,r,c["index"],group)
        a,s,q,*others,last=block
        assert a["kind"]=="case" and a["params"]==c and s["kind"]=="setup"
        assert 0<=a["ties"]<=c["m"] and 0<=a["dups"]<=c["m"]
        assert a["flat"]==last["flat"] and all(re.fullmatch("[0-9a-f]{64}",a[k]) for k in ("flat","ref"))
        assert ids.setdefault(c["m"],(a["flat"],a["ref"]))==(a["flat"],a["ref"])
        info=s["description"]
        validate(c,info,s["nodes"],d,lut)
        validate_outputs(dict(q,ordered=c["ordered"]),"first")
        samples={}
        for v,w in zip(others[::2],others[1::2],strict=True):
            key=v["phase"]
            assert key not in samples
            samples[key]=check_time(v,ARMS,key,PREP[key],1,31)
            validate_outputs(dict(w,ordered=c["ordered"]),key)
        assert last["kind"]=="finish" and last["elapsed"]>=s["elapsed"]>0
        assert r==3 or samples.keys()==PREP.keys()
        extra=dict(**c,run=r,pos=j,cutoff=d,device_sm=h["device"]["sm"],shared_sm=h["device"]["shared"],
                   total_regs=h["device"]["registers"],static=info["cap"]["static_shared"],
                   limit4=info["four"]["active"],limit3=info["three"]["active"],
                   flat=a["flat"],reference=a["ref"],ties=a["ties"],dups=a["dups"],
                   setup=s["elapsed"],elapsed=last["elapsed"])
        yield extra,info,samples
    assert len(ids)==36 and not list(body)


def grid(folder,r,root=RESULTS):
    rows=[v for k in GROUPS for v in parse(folder,k,r,root)]
    assert len(rows)==288 and sorted(t["index"] for t,_,_ in rows)==list(range(288))
    return rows


def preflight(folder):
    check()
    q=grid(folder,3)
    print(len(q),"workloads,",len(ARMS),"arms, D per group",
          sorted({(v["group"],v["cutoff"],v["static"]) for v,_,_ in q}))


def contrasts(t,info,samples):
    for phase,x in samples.items():
        drift={}
        for what,(a,b,copy) in CONTRAST.items():
            if b not in drift:
                aa=pair(x[b],x[copy])
                drift[b]=dict(drift=aa["ratio"],drift_us=aa["delta"],
                              stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2))
            for j,k in enumerate((b,copy)):
                source,destination=x[k],x[a]
                ratios=sorted(v/u for u,v in zip(source,destination))
                delta=sorted(v-u for u,v in zip(source,destination))
                yield dict(index=t["index"],phase=phase,run=t["run"],contrast=what,ref=j,arm=a,base=k,
                           active0=info[k]["active"],active1=info[a]["active"],
                           space0=info[k]["dynamic"],space1=info[a]["dynamic"],
                           **drift[b],**pair(source,destination),lower=ratios[RANK-1],upper=ratios[-RANK],
                           floor=delta[RANK-1])


def label(lo,hi,stable):
    if not stable:
        return "unstable"
    if lo>1.20:
        return "loss"
    if hi<1/1.10:
        return "gain"
    if .95<lo and hi<1.05:
        return "bounded"
    return "unresolved"


def decide(items):
    results={(t["run"],t["ref"]):t for t in items}
    assert len(results)==len(items)==6
    confirmations=[results[r,j] for r in (1,2) for j in (0,1)]
    nominal=[results[r,0] for r in (1,2)]
    stable=all(t["stable"] for t in confirmations)
    v={k:mean(t[k] for t in nominal) for k in ("ratio","delta","old_us","new_us")}
    for r in range(3):
        v["ratio"+str(r)]=results[r,0]["ratio"]
    for field in ("active0","active1","space0","space1"):
        v[field],={t[field] for t in items}
    for field in ("lo","lower","delta_lo","floor","hi","upper"):
        v[field]=(max if field in ("hi","upper") else min)(t[field] for t in confirmations)
    return dict(**v,stable=int(stable),label=label(v["lo"],v["hi"],stable),
                strict=label(v["lower"],v["upper"],stable))


def cases(records):
    configs=check()
    for (i,h,k),v in sorted(by(records,("index","phase","contrast")).items()):
        yield dict(**configs[i],phase=h,contrast=k,**decide(v))


def effect(v,kind="label"):
    # Distinguish crossing the hardware limit and matching the two declarations.
    def at(name,decision):
        return v[name][kind]==decision
    confirmed=at("declaration","loss")
    transition=at("restrict","loss")
    prior=at("before","loss")
    controls=at("below","bounded") and at("placebo","bounded")
    converged=at("after","bounded")
    return dict(confirmed=int(confirmed),transition=int(transition),prior=int(prior),
                neutral=int(controls),converged=int(converged),crossing=int(transition and controls),
                joint=int(confirmed and transition and prior and controls and converged))


def matched(rows):
    configs=check()
    for (i,p),v in sorted(by(rows,("index","phase")).items()):
        arms={t["contrast"]:t for t in v}
        assert set(arms)==set(CONTRAST) and len(v)==8
        status=effect(arms)
        rigorous=effect(arms,"strict")
        yield dict(**configs[i],phase=p,**status,**{"strict_"+k:q for k,q in rigorous.items()},
                   **{f"{k}_{name}":arms[k][name] for k in CONTRAST for name in ("ratio","label","strict")})


def groups(pairs):
    for phase in PREP:
        allrows=[t for t in pairs if t["phase"]==phase]
        for name,sub in [("all",allrows),*((g,[t for t in allrows if t["group"]==g]) for g in GROUPS)]:
            for state in ("any",1,0):
                sample=[t for t in sub if state=="any" or t["extra"]==state]
                counts={}
                for prefix in ("","strict_"):
                    for field in ("confirmed","transition","prior","neutral","converged","crossing","joint"):
                        k=prefix+field
                        counts[k]=sum(t[k] for t in sample)
                yield dict(phase=phase,subset=name,extra=state,n=len(sample),**counts,
                           **{k:median(t[k+"_ratio"] for t in sample) for k in CONTRAST})


def edges(pairs):
    keys=("group","ordered","phase")
    for (g,o,p),sample in sorted(by(pairs,keys).items()):
        seq=sorted(sample,key=lambda v:v["m"])
        for x,y in zip(seq,seq[1:]):
            if y["m"]-x["m"]!=1:
                continue
            yield dict(group=g,ordered=o,phase=p,rows0=x["m"],rows1=y["m"],i=x["index"],j=y["index"],
                       exposed0=x["extra"],exposed1=y["extra"],
                       **{f"{k}_{a}":u[f"{k}_ratio"] for k in CONTRAST for a,u in enumerate((x,y))})


def report(root=RESULTS,dest=ROOT):
    checked=[]
    measures=[]
    for r in range(3):
        for t,info,samples in grid(root/"residency",r,root):
            checked.append(t)
            measures.extend(contrasts(t,info,samples))
    assert len(checked)==864 and len(measures)==288*3*2*8*2
    assert all(len({t["flat"] for t in v})==3 for v in by(checked,("index",)).values())
    summary=list(cases(measures))
    both=list(matched(summary))
    assert len(summary)==4608 and len(both)==576
    for k,v in dict(checks=checked,runs=measures,cases=summary,paired=both,
                    totals=list(groups(both)),edges=list(edges(both))).items():
        write_csv(dest/f"residency_{k}.csv",v)
    print(len(summary),"contrasts,",len(both),"matched conditions. Simultaneous rank",RANK)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        report()
