"""Standalone audit for one-argument edits. Run with python3 -I -S.

Reconstruct the decisions from event samples and the fixed admissions. Read
the reported decisions only to compare. This program does not need numpy,
torch, the other readers, network access, the driver or the build cache.
"""
from collections import defaultdict, Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from math import comb, exp, isclose, log, prod
from pathlib import Path
from random import Random
from statistics import median

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
DEST=RAW/"tables"
DEVICES=set()
CLOCKS=Counter()
POLICIES=("minimum","maximum","extremes","unit","small","boundary","path","uniform")
LIMITS=(("count",(1,2,5,10,20)),("seconds",(.1,.25,1.,5.,30.)))
MEASURES=("alarm","hit","located","miss","unconfirmed","unsupported","tests","seconds","over","over_seconds")


def read(file):
    with file.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def rows(name):
    return read(DEST/("neighbors_"+name+".csv"))


def key(t):
    return int(t["pr"]),int(t["index"])


def close(a,b):
    assert isclose(float(a),float(b),rel_tol=2e-11,abs_tol=2e-11),(a,b)


def check_ranks():
    # Exact bootstrap distribution of a median's rank among 31 pairs.
    n=31
    cdf=[sum(comb(n,j)*i**j*(n-i)**(n-j) for j in range(16,n+1)) for i in range(1,32)]
    assert [sum(40*t<w*n**n for t in cdf)+1 for w in (1,39)]==[11,21]
    # Bonferroni sign limits over all preassigned inputs and both timing modes.
    family=2455*2**5
    assert 20*family*sum(comb(n,i) for i in range(3))<=2**31
    assert 20*family*sum(comb(n,i) for i in range(4))>2**31


def printed(ids):
    values=defaultdict(list)
    for q in read(HERE/"review_pairs.csv"):
        p,i=key(q)
        if p in ids:
            values[p,i].append(float(q["speedup"]))
    fw={(int(q["pr"]),int(q["public"])):float(Fraction(q["old"])/Fraction(q["new"]))
        for q in read(HERE/"fw_public_numbers.csv")}
    for row in read(HERE/"framework_grid.csv"):
        p,i=key(row)
        if p in ids and int(row["public"]):
            values[p,i].append(fw[p,int(row["public"])])
    return {k:exp(sum(map(log,v))/len(v)) for k,v in values.items()}


def argument(p,q):
    """Flatten just the live axes. Independently check derived dimensions."""
    t=json.loads(q["params"])
    if q["frame"] in ("L","J"):
        shape=t.pop("shape")
        if isinstance(shape,str):
            shape=list(map(int,shape.split("x")))
        if p==11053:
            rep,=t.pop("extra")
            assert t.pop("out")==[x*y for x,y in zip(shape,rep,strict=True)]
            assert all(y>0 for y in rep) and max(rep)>1
            t.update({f"r{i}":v for i,v in enumerate(rep)})
        elif q["frame"]=="J":
            perm,=t["extra"]
            assert t.pop("out")==[shape[i] for i in perm]
        t.update({f"d{i}":s for i,s in enumerate(shape)})
    return t


def frame():
    g={key(t):t for t in read(HERE/"neighbors_grid.csv")}
    assert len(g)==2455 and len({(p,v["params"]) for (p,i),v in g.items()})==2455
    assert Counter(t["overlap"] for t in g.values())==dict(public=171,held=9,other=4,new=2271)
    original={key(t):t for t in read(HERE/"neighbors_origins.csv")}
    panels=defaultdict(dict)
    for (p,i),t in g.items():
        panels[p][i]=t
    assert len(panels)==17
    public=printed(panels)
    assert set(public)==set(original) and len(public)==171
    sources={}
    for (p,i),t in g.items():
        if t["overlap"]=="public":
            j=int(t["prior_index"])
            assert original[p,j]["params"]==t["params"]
            sources[p,i]=public[p,j]
    assert len(sources)==171
    edge=defaultdict(set)
    proposals=read(HERE/"neighbors_edits.csv")
    assert len(proposals)==3668
    for item in proposals:
        if item["status"]!="test":
            continue
        p,i=key(item)
        j=int(item["target"])
        assert (p,i) in sources and (p,j) not in sources
        left=argument(p,g[p,i])
        right=argument(p,g[p,j])
        axis=item["axis"]
        v,w=int(item["base"]),int(item["value"])
        assert left[axis]==v and right==dict(left,**{axis:w}) and v!=w
        edge[p,i,j].add(item["action"])
    for (p,i,j),ops in edge.items():
        a,b=argument(p,g[p,i]),argument(p,g[p,j])
        k,=[k for k in a if a[k]!=b[k]]
        assert (b[k]==a[k]+1)==("plus" in ops)
        assert (b[k]==a[k]-1)==("minus" in ops)
    assert {(p,j) for p,i,j in edge}==set(g)-set(sources)
    assert sum(bool({"plus","minus"}&v) for v in edge.values())==975
    return panels,sources,edge


def measure(t):
    assert t["inner"]==1 and t["prep"]=="evict"
    assert len(t["order"])==31 and all(sorted(o)==sorted(t["samples"]) for o in t["order"])
    assert all(len(x)==31 and min(x)>0 for x in t["samples"].values())
    rr={k:[int(Fraction(str(z))*1000000) for z in t["samples"][k]] for k in ("new","old","aa")}
    stats={}
    for src,dst in (("old","new"),("aa","new"),("old","aa")):
        aligned=list(zip(rr[src],rr[dst],strict=True))
        ratios=sorted(Fraction(y,x) for x,y in aligned)
        deltas=sorted(y-x for x,y in aligned)
        stats[src,dst]=(ratios,deltas)
    return stats


def events(p,trial,grid):
    dry=trial==3
    folder=HERE/"attempts/neighbors_preflight" if dry else RAW/"neighbors"
    with gzip.open(folder/f"{p}-{trial}.jsonl.gz","rt",encoding="utf-8") as f:
        records=[json.loads(line) for line in f]
    head,settings=records[:2]
    assert head["kind"]=="env" and records[-1]["kind"]=="done"
    assert settings["kind"]=="configuration" and settings["smoke"]==dry
    assert settings["pr"]==p and settings["run"]==trial and settings["n"]==len(grid)
    assert settings["input_seed"]==100000*p+10000*trial+7649
    assert settings["phase"]==("direct" if p==10441 else "graph")
    DEVICES.add(tuple(str(head[k]) for k in ("gpu","driver","python","cuda","nvcc","packages")))
    for name in ("neighbors_design.py","neighbors.py","neighbors_grid.csv","neighbors_order.csv",
                 "neighbors_origins.csv","neighbors_edits.csv","NEIGHBORS.md","NEIGHBORS_BUDGET.md"):
        allowed=[HERE/name,*(HERE/"provenance").glob("*/"+name)]
        assert any(hashlib.sha256(path.read_bytes()).hexdigest()==head["digest"][name] for path in allowed)
    assert head["seed"]==7410027+p*100000+trial*10007
    order=sorted(grid)
    Random(head["seed"]).shuffle(order)
    assert settings["indices"]==order
    for t in records:
        if "hw" in t:
            assert t["hw"]["other"]==0
            CLOCKS[t["hw"]["sm"],t["hw"]["mem"]]+=1
    assert records[-2]["kind"]=="complete" and records[-2]["count"]==len(order)
    bundle=defaultdict(list)
    for t in records[2:-2]:
        assert t["pr"]==p and t["run"]==trial and t["index"]==order[t["pos"]]
        bundle[t["index"]].append(t)
    assert list(bundle)==order
    out={}
    bad=[]
    for i,seq in bundle.items():
        assert seq[0]["kind"]=="open_input" and seq[-1]["kind"]=="close_input"
        q=json.loads(seq[0]["q"])
        for name,v in json.loads(grid[i]["params"]).items():
            assert v==q[name]
        assert q["pr"]==p and q["index"]==i
        times=[v for v in seq if v["kind"]=="time"]
        valid=seq[-1]["ok"]
        checks=[v for v in seq if v["kind"] in ("reference","check","finish","invalid")]
        assert checks and valid==all(v.get("valid",False) for v in checks)
        if dry:
            assert not times
        if not valid:
            bad.append(i)
        else:
            frame=grid[i]["frame"]
            active=[v for v in checks if v["kind"]=="check"]
            stages=["initial","capture" if frame in ("K","L") else "captured"]
            if not dry or frame not in ("J","FW"):
                stages.extend(("graph","direct"))
            assert Counter(v["stage"] for v in active)==Counter(stages)
            assert all(v["intact"] and v.get("guards",True) for v in active)
            if not dry:
                assert sorted(v["phase"] for v in times)==["direct","graph"]
        assert seq[-1]["cost"]>0
        if not dry:
            out[i]=seq[-1]["cost"],({t["phase"]:measure(t) for t in times} if valid else {})
    assert records[-2]["failures"]==bad
    return out


def decide(samples):
    result=dict(loss=0,gain=0,plus2=0,joint_loss=0,joint_gain=0,joint_plus2=0)
    valid=all(samples)
    alarm=bool(samples[0]) and samples[0]["old","new"][0][15]>Fraction(6,5)
    result.update(valid=valid,alarm=alarm,stable=False,located=0)
    if not valid:
        return result
    stable=True
    refs=[]
    for m in samples[1:]:
        r,d=m["old","aa"]
        stable &= Fraction(20,21)<=r[15]<=Fraction(21,20) or abs(d[15])<2000000
        refs.extend([m["old","new"],m["aa","new"]])
    result.update(stable=stable)
    for pre,j in (("",10),("joint_",2)):
        lo=min(t[j] for t,d in refs)
        hi=max(t[-1-j] for t,d in refs)
        delta=min(d[j] for t,d in refs)
        result[pre+"loss"]=int(stable and lo>Fraction(6,5))
        result[pre+"gain"]=int(stable and hi<Fraction(10,11))
        result[pre+"plus2"]=int(result[pre+"loss"] and delta>2000000)
    result.update(located=alarm*result["loss"])
    result["ratio"]=median(v["old","new"][0][15] for v in samples)
    result["delta"]=median(v["old","new"][1][15] for v in samples)/1e6
    return result


def panels(grid,sources):
    expected={(p,i,phase):row for row in rows("inputs") for p,i in [key(row)] for phase in [row["phase"]]}
    reported={(int(q["pr"]),q["phase"]):q for q in rows("panels")}
    assert len(expected)==4910 and len(reported)==34
    fresh={}
    admission={}
    for p,inputs in grid.items():
        events(p,3,inputs)
        logs=[events(p,r,inputs) for r in range(3)]
        for phase in ("graph","direct"):
            comparisons=defaultdict(list)
            pub=[]
            for i in inputs:
                seq=[log[i][1].get(phase) for log in logs]
                decision=decide(seq)
                decision["cost"]=logs[0][i][0]
                fresh[p,i,phase]=decision
                row=expected[p,i,phase]
                for run,x in enumerate(seq):
                    if x:
                        close(row[f"aa{run}"],x["old","aa"][0][15])
                for field,v in decision.items():
                    close(row[field],v)
                if (p,i) in sources:
                    close(sources[p,i],row["printed"])
                    pub.append(decision)
                    for r,rec in enumerate(seq):
                        if rec:
                            for ref in ("old","aa"):
                                comparisons[r,ref].append(rec[ref,"new"][0][15])
                    decision["published"]=sources[p,i]>=1.1
            def opens(key):
                raw=comparisons[key]
                return (len(raw)==len(pub) and prod(raw)<=Fraction(10,11)**len(pub)
                        and max(raw)<=Fraction(6,5))
            replay=all(t["stable"] for t in pub) and opens((0,"old"))
            repeat=replay and all(opens((r,a)) for r in range(3) for a in ("old","aa"))
            admission[p,phase]=dict(fixed=True,replay=replay,repeat=repeat)
            result=reported[p,phase]
            assert [int(result[k]) for k in ("replay","repeat")]==[replay,repeat]
            added=[fresh[p,i,phase] for i in inputs if (p,i) not in sources]
            for k in ("gain","loss","alarm","located","plus2","joint_loss","joint_plus2"):
                close(result[k],sum(r[k] for r in added))
    assert len(DEVICES)==1 and CLOCKS
    print("Checked 17 preflights and 51 timing logs",dict(CLOCKS))
    return fresh,admission


def select(p,mode,sample):
    if (p in [32396,38602,40941,45312,51131,72225,77098,78409])!=(sample=="framework"):
        return None
    return mode if mode!="primary" else "direct" if p==10441 else "graph"


def links(grid,edge,fresh,admission):
    values={}
    keys=["loss","reversal","joint_reversal","reversal2","joint_reversal2","local_reversal"]
    for (p,i,j),operations in edge.items():
        a=argument(p,grid[p][i])
        b=argument(p,grid[p][j])
        axis,=[k for k in a if b[k]!=a[k]]
        eligible={"all"}
        if abs(a[axis]-b[axis])==1:
            eligible.update(["unit","unit_arity" if axis=="k" or axis.startswith("r") else "unit_shape"])
            if grid[p][j]["overlap"]=="new":
                eligible.add("unit_outside")
        if any(s.startswith("power") for s in operations):
            eligible.add("boundary")
        eligible.update(operations&{"half","small"})
        for phase in ("direct","graph"):
            q=fresh[p,i,phase]
            u=fresh[p,j,phase]
            fast=q["published"]*q["gain"]
            strict=q["published"]*q["joint_gain"]
            values[p,i,j,phase]=(eligible,dict(loss=u["loss"],reversal=fast*u["loss"],
                                              joint_reversal=strict*u["joint_loss"],
                                              reversal2=fast*u["plus2"],joint_reversal2=strict*u["joint_plus2"],
                                              local_reversal=q["gain"]*u["loss"]))
    reports=rows("links")
    assert len(reports)==len(values)
    for t in reports:
        p,i,j=[int(t[k]) for k in ("pr","origin","target")]
        flags,expected=values[p,i,j,t["phase"]]
        assert ("unit" in flags)==bool(int(t["unit"]))
        for k,v in expected.items():
            close(t[k],v)
    totals=rows("summary")
    assert len(totals)==144
    for q in totals:
        sample,mode,label,edits=[q[v] for v in ("sample","mode","gate","edits")]
        group={p:phase for p in grid if (phase:=select(p,mode,sample)) and admission[p,phase][label]}
        chosen={(p,i,j):t for (p,i,j,m),(flags,t) in values.items() if group.get(p)==m and edits in flags}
        close(q["changes"],len(group))
        close(q["links"],len(chosen))
        close(q["destinations"],len({(p,j) for p,i,j in chosen}))
        close(q["origins"],len({(p,i) for p,i,j in chosen}))
        for k in keys:
            positives=[ids for ids,t in chosen.items() if t[k]]
            close(q[k+"_links"],len(positives))
            close(q[k+"_origins"],len({(p,i) for p,i,j in positives}))
            close(q[k+"_destinations"],len({(p,j) for p,i,j in positives}))
            close(q[k+"_prs"],len({p for p,i,j in positives}))
        if mode=="primary" and edits=="unit":
            print(sample,label,"unit reversal",q["reversal_prs"],"/",q["changes"],"simultaneous",q["joint_reversal_prs"])


def direct(seq,n,limit):
    elapsed=0.
    for count,(alert,loc,cost) in enumerate(seq,1):
        elapsed+=cost
        if elapsed>limit:
            return 0,0,count,elapsed,1,elapsed-limit
        if alert:
            return 1,loc,count,elapsed,0,0.
        if count==n or elapsed>=limit:
            break
    return 0,0,count,elapsed,0,0.


def permutation_count(seq,n):
    # Each position that is actually tested is either the first alarm, or
    # another randomly chosen negative. Compute those probabilities separately.
    n=min(n,len(seq))
    alarms=[t for t in seq if t[0]]
    rest=[t for t in seq if not t[0]]
    survival=Fraction(1)
    cost=trials=loc=0
    for j in range(n):
        if not survival:
            break
        trials+=survival
        first=survival/(len(seq)-j)
        loc+=first*sum(x[1] for x in alarms)
        cost+=first*sum(x[2] for x in alarms)
        survival-=first*len(alarms)
        if rest:
            cost+=survival*sum(x[2] for x in rest)/len(rest)
    return 1-survival,loc,trials,cost,0,0.


def permutation_time(seq,p):
    rng=Random(310670000+p)
    totals={x:[0.]*6 for x in LIMITS[1][1]}
    for _ in range(8192):
        values=list(seq)
        for j in range(len(values)-1,0,-1):
            i=rng.randrange(j+1)
            values[i],values[j]=values[j],values[i]
        for k,q in totals.items():
            for j,t in enumerate(direct(values,len(seq),k)):
                q[j]+=t/8192
    return totals


def budgets(grid,fresh):
    official=rows("budget_prs")
    expected={(int(r["pr"]),r["policy"],r["kind"],float(r["limit"])):r for r in official}
    assert len(expected)==len(official)==1360
    orders=defaultdict(dict)
    for item in read(HERE/"neighbors_order.csv"):
        p,i=key(item)
        orders[p][i]=item
    observed=defaultdict(Counter)
    for p,inputs in grid.items():
        sample,=[panel for panel in ("later","framework") if select(p,"primary",panel)]
        phase=select(p,"primary",sample)
        more={i:fresh[p,i,phase] for i,t in inputs.items() if t["overlap"]!="public"}
        assert more.keys()==orders[p].keys()
        seq={j:(v["alarm"],v["loss"],v["cost"]) for j,v in more.items()}
        base=[seq[j] for j in sorted(seq)]
        harm=int(any(v[1] for v in base))
        random_time=permutation_time(base,p)
        for rule in POLICIES:
            if rule!="uniform":
                ids=sorted(seq,key=lambda j:int(orders[p][j][rule]))
                assert [int(orders[p][j][rule]) for j in ids]==list(range(1,len(more)+1))
                tests=[seq[i] for i in ids]
            for kind,limits in LIMITS:
                for k in limits:
                    if rule=="uniform":
                        got=permutation_count(base,k) if kind=="count" else random_time[k]
                    else:
                        got=direct(tests,k,float("inf")) if kind=="count" else direct(tests,len(tests),k)
                    alarm,located,count,seconds,over,extra=got
                    hit=harm*alarm
                    result=(alarm,hit,located,harm-hit,hit-located,alarm-hit,count,seconds,over,extra)
                    rec=expected[p,rule,kind,k]
                    summary=observed[sample,rule,kind,k]
                    for name,value in zip(MEASURES,result,strict=True):
                        close(rec[name],value)
                        summary[name]+=value
                    if rule!="uniform":
                        assert rec["first"]==(str(ids[count-1]) if alarm else "")
                    elif kind=="seconds":
                        summary["variance"]+=located*(1-located)/8191
    grouped=rows("budgets")
    assert len(grouped)==len(observed)==160
    for rec in grouped:
        q=observed[rec["sample"],rec["policy"],rec["kind"],float(rec["limit"])]
        for name in MEASURES:
            close(rec[name],q[name])
        close(rec["mc_se"],q["variance"]**.5)
    print("Checked 1,360 PR decisions and 160 aggregate budget rows")


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    check_ranks()
    grid,public,edge=frame()
    fresh,admission=panels(grid,public)
    links(grid,edge,fresh,admission)
    budgets(grid,fresh)


if __name__=="__main__":
    main()
