"""Replay all invariants and both confirmations for the historical TopK case."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean,median
import re

from .bias_check import check_time
from .bounds_build import validate
from .bounds_design import ARMS,EDGES,EVIDENCE,PARTS,PREP,check,data_seed,schedule,seed
from .bounds_nodes import machine,stats
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,lower_rank,pair,write_csv

FAMILY=372*2*2*2*5*3
RANK=lower_rank(31,FAMILY)
CONTRASTS=("total","launch","declaration")


def check_stage(row,c,stage):
    assert row["kind"]=="check" and row["stage"]==stage
    assert row["same"] and not row["errors"]
    assert row["details"].keys()==row["equal_indices"].keys()==ARMS.keys()
    assert row["equal_indices"]["old"] and row["equal_indices"]["aa"]
    for t in row["details"].values():
        assert all(t[key] for key in ("ok","safe","bounds","distinct","lookup","values"))
        assert not c["ordered"] or t["ordered"]


def parse(folder,part,r,root=RESULTS):
    jobs=schedule(part,r)
    raw=data(folder/f"{part}-{r}.jsonl.gz")
    env,head=raw[:2]
    assert env["seed"]==seed(part,r)
    assert head["kind"]=="panel" and head["part"]==part and head["run"]==r and head["smoke"]==(r==3)
    assert head["library"]==validate(root)
    assert head["machine"]==read(root/"bounds_machine.csv")
    lut=machine(head["machine"])
    body=iter(raw[2:-2])
    for pos,c in enumerate(jobs):
        rows=[next(body) for _ in range(5 if r==3 else 9)]
        a,d,g,s,*timed,e=rows
        for t in rows:
            assert (t["part"],t["run"],t["index"],t["pos"])==(part,r,c["index"],pos)
        assert a["kind"]=="case" and a["params"]==c and a["data_seed"]==data_seed(c,r)
        assert all(re.fullmatch("[0-9a-f]{64}",a[k]) for k in ("flat","ref"))
        assert 0<=a["ties"]<=c["m"] and 0<=a["repeated"]<=c["m"]
        check_stage(d,c,"direct")
        check_stage(g,c,"graph")
        assert s["kind"]=="setup" and s["elapsed"]>0
        desc=stats(c,s["nodes"],lut)
        assert desc==s["description"]
        assert e["kind"]=="finish" and e["flat"]==a["flat"] and e["seconds"]>=s["elapsed"]
        times={}
        for t,q in zip(timed[::2],timed[1::2]):
            phase=t["phase"]
            assert phase not in times
            times[phase]=check_time(t,ARMS,phase,PREP[phase],1,31)
            check_stage(q,c,phase)
        assert r==3 or set(times)==PREP.keys()
        checks=[d,g,*timed[1::2]]
        assert all(z["equal_indices"]==d["equal_indices"] for z in checks)
        meta=dict(**c,run=r,pos=pos,flat=a["flat"],reference=a["ref"],ties=a["ties"],
                  repeated=a["repeated"],seconds=e["seconds"],setup_s=s["elapsed"],
                  **{"equal_"+k:int(v) for k,v in d["equal_indices"].items()})
        yield meta,desc,times
    assert not list(body) and raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(jobs)


def grid(folder,r,root=RESULTS):
    rows=[v for part in PARTS for v in parse(folder,part,r,root)]
    assert sorted(a["index"] for a,_,_ in rows)==list(range(372))
    inputs={}
    for a,_,_ in rows:
        assert inputs.setdefault((a["count"],a["dtype"]),a["flat"])==a["flat"]
    assert len(set(inputs.values()))==len(inputs)
    return rows


def compare(x,y):
    assert len(x)==len(y)==31 and RANK>0
    p=pair(x,y)
    ratios=sorted(b/a for a,b in zip(x,y))
    gaps=sorted(b-a for a,b in zip(x,y))
    return dict(**p,lower=ratios[RANK-1],upper=ratios[-RANK],absolute=gaps[RANK-1])


def contrasts(a,d,times):
    for edge,(old,aa,cap,new) in EDGES.items():
        for phase,samples in times.items():
            drift=pair(samples[old],samples[aa])
            stable=(1/1.05<=drift["ratio"]<=1.05 or abs(drift["delta"])<2)
            for label,after,bases in (("total",new,(old,aa)),("launch",cap,(old,aa)),
                                      ("declaration",new,(cap,))):
                for j,base in enumerate(bases):
                    yield dict(index=a["index"],run=a["run"],edge=edge,phase=phase,contrast=label,ref=j,
                        base=base,after=after,bx0=d[base]["threads"],bx1=d[after]["threads"],
                        registers0=d[base]["registers"],registers1=d[after]["registers"],
                        same_code=int(d[base]["instructions"]==d[after]["instructions"]),
                        drift=drift["ratio"],drift_us=drift["delta"],stable=int(stable),
                        **compare(samples[base],samples[after]))


def verdict(lo,hi,stable):
    if not stable:
        return "unstable"
    if lo>1.20:
        return "loss"
    if hi<1/1.10:
        return "gain"
    return "other"


def combine(series):
    lookup={(t["run"],t["ref"]):t for t in series}
    nref=1 if series[0]["contrast"]=="declaration" else 2
    assert len(lookup)==len(series) and set(lookup)==set(product(range(3),range(nref)))
    ref=[lookup[r,0] for r in (1,2)]
    confirmation=[v for v in series if v["run"] in (1,2)]
    stable=all(t["stable"] for t in confirmation)
    q={}
    for j in ("bx0","bx1","registers0","registers1","same_code"):
        assert all(t[j]==series[0][j] for t in series)
        q[j]=series[0][j]
    for j in ("old_us","new_us","ratio","delta"):
        q[j]=mean(v[j] for v in ref)
    for j in ("lo","lower","delta_lo","absolute"):
        q[j]=min(t[j] for t in confirmation)
    for j in ("hi","upper"):
        q[j]=max(t[j] for t in confirmation)
    for r in range(3):
        q["ratio"+str(r)]=lookup[r,0]["ratio"]
    q["screen"]=verdict(q["ratio0"],q["ratio0"],lookup[0,0]["stable"])
    label=verdict(q["lo"],q["hi"],stable)
    strict=verdict(q["lower"],q["upper"],stable)
    return dict(**q,stable=int(stable),label=label,strict=strict,
                loss2us=int(label=="loss" and q["delta_lo"]>2),
                strict2us=int(strict=="loss" and q["absolute"]>2))


def outcomes(measures):
    keys=("index","edge","phase","contrast")
    settings=check()
    for (i,p,h,k),v in sorted(by(measures,keys).items()):
        yield dict(**settings[i],edge=p,phase=h,contrast=k,**combine(v))


def select(summary):
    for _,items in sorted(by(summary,("edge","phase","index")).items()):
        d={t["contrast"]:t for t in items}
        total=d["total"]
        assert len(items)==len(d)==3
        others={}
        for k in CONTRASTS[1:]:
            for j in ("ratio","label","strict","delta","lo","hi","loss2us"):
                others[f"{k}_{j}"]=d[k][j]
        yield dict(**total,**others)


def evidence(rows):
    original={(int(t["source"]),int(t["id"])):t for t in read(EVIDENCE)}
    for t in rows:
        p,i=t["source"],t["external"]
        if not p:
            continue
        v=original[p,i]
        earlier=p==60314
        main=int((t["dtype"]==32 and t["ordered"]==1) if earlier else t["match"])
        target=(float(v["after"])/float(v["before"]) if earlier else 1+float(v["reported_delta"]))
        yield dict(**t,main=main,reported_ratio=target,same_sign=int((target-1)*(t["ratio"]-1)>0),
                   opposite=int((target<1 and t["label"]=="loss") or (target>1 and t["label"]=="gain")))


def subsets(rows):
    yield "all",rows
    for part in PARTS:
        yield part,[t for t in rows if t["part"]==part]
    yield "original",[t for t in rows if t["source"]==60314 and t["dtype"]==32 and t["ordered"]==1]
    yield "field",[t for t in rows if t["match"]]
    yield "same_block",[t for t in rows if t["n"]<=512]
    yield "smaller_block",[t for t in rows if t["n"]>512]


def totals(summary):
    for (p,h,k),items in sorted(by(summary,("edge","phase","contrast")).items()):
        for scope,rows in subsets(items):
            assert rows
            yield dict(edge=p,phase=h,contrast=k,scope=scope,n=len(rows),ratio=median(t["ratio"] for t in rows),
                       worst=max(t["ratio"] for t in rows),best=min(t["ratio"] for t in rows),
                       **{j:sum(t["label"]==j for t in rows) for j in ("gain","loss","other","unstable")},
                       **{"strict_"+j:sum(t["strict"]==j for t in rows) for j in ("gain","loss")},
                       **{j:sum(t[j] for t in rows) for j in ("loss2us","strict2us")})


def agree(rows):
    # Same input on different source backgrounds, never count this as an independent change.
    for (h,k),items in sorted(by(rows,("phase","contrast")).items()):
        for scope,g in subsets(items):
            pairs=by(g,("index",))
            counts=Counter()
            for group in pairs.values():
                a,b=sorted(group,key=lambda t:t["edge"])
                assert a["edge"]==60314 and b["edge"]==63431
                counts[a["label"],b["label"]]+=1
            for (v,w),n in sorted(counts.items()):
                yield dict(phase=h,contrast=k,scope=scope,first=v,second=w,n=n,total=len(pairs))


def switches(rows):
    # Adjacent measurements at fixed dtype and rank. k=32 for both one-variable panels.
    for panel,fixed,moving in (("rows","n","m"),("length","m","n")):
        # Reinclude overlapping row and length points after design de-duplication.
        from .bounds_design import shapes
        inputs={("x".join(map(str,s)),dt,k,o) for part,s,dt,k,o,*_ in shapes() if part==panel}
        eligible=[t for t in rows if (t["shape"],t["dtype"],t["k"],t["ordered"]) in inputs]
        for (p,h,dt,num),members in sorted(by(eligible,("edge","phase","dtype",fixed)).items()):
            seq=sorted(members,key=lambda t:t[moving])
            assert len(seq)==len({t[moving] for t in seq})
            for a,b in zip(seq,seq[1:]):
                yield dict(panel=panel,edge=p,phase=h,dtype=dt,fixed=fixed,value=num,moving=moving,
                    left=a[moving],right=b[moving],step=b[moving]-a[moving],
                    i=a["index"],j=b["index"],ratio0=a["ratio"],ratio1=b["ratio"],
                    label0=a["label"],label1=b["label"],swing=b["ratio"]/a["ratio"],
                    flip=int({a["label"],b["label"]}=={"gain","loss"}),
                    strict_flip=int({a["strict"],b["strict"]}=={"gain","loss"}))


def report(root=RESULTS,dest=ROOT):
    checks=[]
    runs=[]
    for r in range(3):
        for meta,desc,times in grid(root/"bounds",r,root):
            checks.append(meta)
            runs.extend(contrasts(meta,desc,times))
    assert len(checks)==372*3 and len(runs)==372*3*2*2*5
    for group in by(checks,("index",)).values():
        assert len({t["flat"] for t in group})==3
    summary=list(outcomes(runs))
    main=list(select(summary))
    proofs=list(evidence(main))
    assert len(summary)==372*2*2*3 and len(main)==372*2*2 and sum(t["main"] for t in proofs)==48
    for key,table in dict(checks=checks,runs=runs,summary=summary,cases=main,reported=proofs,
                          totals=list(totals(summary)),agreement=list(agree(summary)),switches=list(switches(main))).items():
        write_csv(dest/f"bounds_{key}.csv",table)
    print(len(main),"paired total effects",len(summary),"contrasts, simultaneous rank",RANK)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",type=Path)
    args=parser.parse_args()
    if args.smoke:
        check()
        print(len(grid(args.smoke,3)),"historical TopK checks")
    else:
        report()
