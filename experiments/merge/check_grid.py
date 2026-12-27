"""Reconstruct the second study's factorial grids with Python's standard library.

Use the primary ledger for eligibility and prior results, derive all settings
from scratch, and infer adjacency from the parameter values. No imports from
other study modules. Check conclusions against the published summary last.
"""
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations, product
import json
from math import comb, isfinite, prod
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"results"
RUNS=range(3)
SLOW=1.20
FAST=1/1.10


def table(name):
    with (ROOT/"tables"/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def packed(t):
    return json.dumps(t,sort_keys=True,separators=(",",":"))


def differences(x,y):
    """Return counts (number of changed structures, total number of changes)."""
    if x==y:
        return (0,0)
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        terms=[differences(x[k],y[k]) for k in x]
    elif isinstance(x,list):
        if len(x)!=len(y):
            return (1,1)
        terms=[differences(a,b) for a,b in zip(x,y,strict=True)]
    else:
        return (0,1)
    return tuple(sum(c) for c in zip(*terms))


def cross(x,y):
    """Cross scalar values, but replace a variable-length list in its entirety."""
    if x==y:
        yield x
    elif isinstance(x,dict):
        for row in product(*(cross(value,y[key]) for key,value in x.items())):
            yield dict(zip(x,row,strict=True))
    elif isinstance(x,list) and len(x)==len(y):
        for row in product(*(cross(a,b) for a,b in zip(x,y,strict=True))):
            yield list(row)
    else:
        yield x
        yield y


def plans():
    groups=defaultdict(dict)
    for r in table("workload_index"):
        if r["state"]=="confirmed" and r["frame"] in "IJKLM":
            p,i=int(r["pr"]),int(r["index"])
            assert int(r["admitted"])==int(r["selected"])==1
            assert i not in groups[p] and int(r["dev"])==(i==0)
            assert r["phase"]==("direct" if r["frame"]=="I" else "graph")
            groups[p][i]=r
    assert len(groups)==10 and all(sorted(g)==list(range(17)) for g in groups.values())
    designs,prior,pruned={},defaultdict(set),Counter()
    for p,g in groups.items():
        inputs={k:json.loads(t["parameters"]) for k,t in g.items() if k!=0}
        prior[p]={packed(q) for q in inputs.values()}
        assert len(prior[p])==16
        gain=[j for j in inputs if max(float(g[j]["hi"+r]) for r in "12")<FAST]
        for i,a in inputs.items():
            loss=min(float(g[i]["lo"+r]) for r in "12")>SLOW
            assert loss==bool(int(g[i]["confirmed"]))
            if not loss:
                continue
            j=min(gain,key=lambda k:(*differences(a,inputs[k]),k))
            b=inputs[j]
            known=any(differences(a,inputs[k])==(0,1) for k in gain)
            positions=set()
            for cell in cross(a,b):
                if p==4989:
                    if cell["shape"][1]!=cell["extra"][0][1]:
                        continue  # shared dimension is a single design factor
                    if cell["shape"][0]<cell["extra"][0][0]:
                        pruned["gather"]+=1
                        continue
                if p==11053 and prod(cell["shape"])*prod(cell["scale"][0])>2**26:
                    pruned["tile"]+=1
                    continue
                positions.add(packed(cell))
            assert {packed(a),packed(b)}<=positions
            designs[p,i]=(j,packed(a),packed(b),positions,known)
    points={p:set.union(*(v[3] for (q,_),v in designs.items() if p==q)) for p in groups}
    assert pruned=={"gather":2,"tile":1}
    assert len(designs)==22 and sum(len(v[3]) for v in designs.values())==97
    assert sum(len(v) for v in points.values())==82
    assert sum(len(v-prior[p]) for p,v in points.items())==43
    return designs,points,prior


def geometry(points):
    """A scalar edge is at distance one. A face is an induced four-cycle."""
    cells={u:json.loads(u) for u in points}
    adjacent=defaultdict(set)
    for a,b in combinations(sorted(points),2):
        if differences(cells[a],cells[b])==(0,1):
            adjacent[a].add(b)
            adjacent[b].add(a)
    links={(a,b) for a in points for b in adjacent[a] if a<b}
    squares=set()
    for a,neighbors in list(adjacent.items()):
        for b,c in combinations(sorted(neighbors),2):
            for d in adjacent[b]&adjacent[c]:
                if a<min(b,c,d) and d not in neighbors and (b,c) not in links:
                    squares.add((a,b,c,d))
    return links,squares


def ranks():
    n=31
    # Exact finite bootstrap law for an odd sample median.
    ordinary=next(k for k in range(1,n+1) if
                  40*sum(comb(n,j)*k**j*(n-k)**(n-j) for j in range(n//2+1,n+1))>=n**n)
    strict=max(k for k in range(n) if
               20*(82*2*2*3*2)*sum(comb(n,j) for j in range(k))<=2**n)
    assert strict==5 and ordinary>strict
    return ordinary,strict


def samples(t):
    s=t["samples"]
    assert t["prep"]=="evict" and t["inner"]==1
    assert set(s)=={"old","new","aa"} and len(t["order"])==31
    assert all(sorted(q)==sorted(s) for q in t["order"])
    assert all(len(v)==31 and all(isfinite(x) and x>0 for x in v) for v in s.values())
    return [sorted(b/a for a,b in zip(s[base],s["new"],strict=True)) for base in ("old","aa")]


def read_raw(p,points):
    times=defaultdict(list)
    invalid=set()
    for run in RUNS:
        with gzip.open(ROOT/"later_grid"/f"{p}-{run}.jsonl.gz","rt",encoding="utf8") as f:
            raw=[json.loads(line) for line in f]
        assert raw[0]["kind"]=="env" and raw[-1]["kind"]=="done"
        assert raw[1]["kind"]=="configuration" and raw[1]["smoke"] is False
        assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(points)
        logs=defaultdict(list)
        for row in raw[2:-2]:
            assert (row["pr"],row["run"])==(p,run)
            logs[row["index"]].append(row)
        assert sorted(logs)==list(range(len(points)))
        found=set()
        failed=set()
        for index,group in logs.items():
            first,= [r["record"] for r in group if r["kind"]=="settings"]
            assert first["index"]==index and first["pr"]==p
            param=packed(json.loads(first["parameters"]))
            assert param in points and param not in found
            found.add(param)
            assert group[-1]["kind"] in ("invalid","finish")
            validations=[r for r in group if r["kind"] in ("reference","check")]
            assert validations
            if not all(t["valid"] for t in validations):
                invalid.add(param)
                failed.add(index)
                continue
            assert group[-1]["kind"]=="finish" and group[-1]["valid"]
            phase="direct" if p==28713 else "graph"
            clock,=[t for t in group if t["kind"]=="time" and t["phase"]==phase]
            times[param].append(samples(clock))
        assert failed==set(raw[-2]["failures"]) and found==points
    return {z:times[z] for z in points if z not in invalid}


def intervals(times,strict):
    k=ranks()[strict]
    result={}
    for name,runs in times.items():
        assert len(runs)==3
        result[name]=[(record[k-1],record[-k]) for r in runs for record in r[:1+int(strict)]]
    return result


def label(bounds):
    if not bounds:
        return "invalid"
    if min(lo for lo,_ in bounds)>SLOW:
        return "loss"
    high=max(hi for _,hi in bounds)
    if high<FAST:
        return "gain"
    return "within" if high<=SLOW else "open"


def direction(num,den):
    if all(lo/h>SLOW for (lo,_),(_,h) in zip(num,den,strict=True)):
        return 1
    if all(hi/l<1/SLOW for (_,hi),(l,_) in zip(num,den,strict=True)):
        return -1
    return 0


def face(a,b,c,d):
    def mul(u,v):
        return [(l*lo,h*hi) for (l,h),(lo,hi) in zip(u,v,strict=True)]
    different=bool(direction(mul(a,d),mul(b,c)))
    opposite=direction(b,a)*direction(d,c)<0 or direction(c,a)*direction(d,b)<0
    assert not opposite or different
    return different,opposite


def count(p,prior,designs,points,bounds):
    labels={k:label(bounds.get(k,[])) for k in points}
    values=Counter(cells=len(points))
    values.update("cells_"+v for v in labels.values())
    edges,squares,paired=set(),set(),set()
    inputs={}
    for (q,i),(j,a,b,options,known) in designs.items():
        if p!=q:
            continue
        values["losses"]+=1
        links,faces=geometry(options)
        links={(x,y) for x,y in links if x in bounds and y in bounds}
        edges.update(links)
        squares.update(f for f in faces if set(f)<=bounds.keys())
        loss=labels[a]=="loss"
        gain=labels[b]=="gain"
        if loss and gain:
            paired.update(links)
        neighbors={k for pair in links if a in pair and loss for k in pair if k!=a}
        good={k for k in neighbors if labels[k]=="gain"}
        clear=any(labels[k] in ("gain","within") for k in neighbors)
        flags=dict(original_gain=known,rep_loss=loss,rep_gain=gain,pair=loss and gain,
                   one_gain=bool(good),one_clear=clear,new_gain=bool(good-prior),
                   requires_new=bool(good) and not bool(good&prior))
        inputs[i]={"gain":j,**{k:int(v) for k,v in flags.items()}}
        values.update(k for k,v in flags.items() if v)
        values["paired_gain"]+=int(gain and bool(good))
        values["additional"]+=int(not known and bool(good))
    for x,y in edges:
        values["edges"]+=1
        if {labels[x],labels[y]}=={"gain","loss"}:
            values["flips"]+=1
            values["fresh"]+=int(not {x,y}<=prior)
            values["paired_flip"]+=int((x,y) in paired)
    for f in squares:
        hit,opposed=face(*(bounds[k] for k in f))
        values.update(face_valid=1,face_interaction=int(hit),face_opposed=int(opposed))
    return inputs,values


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O")
    designs,points,original=plans()
    raw={p:read_raw(p,z) for p,z in points.items()}
    print("10 PRs, 22 held losses, 100 combinations, 3 excluded, 82 distinct inputs, 43 additions.")
    print("Ordinary and simultaneous lower ranks",*ranks())
    for method in ("ordinary","joint"):
        outcomes={}
        by_pr={}
        for p,z in points.items():
            inputs,by_pr[p]=count(p,original[p],designs,z,intervals(raw[p],method=="joint"))
            outcomes.update({(p,i):t for i,t in inputs.items()})
        # The CSVs below have no role in the choice of a grid, a timing or a decision.
        assert len(outcomes)==22
        for t in table("later_grid_replication"):
            if t["method"]==method and t["primary"]=="1":
                computed=outcomes.pop((int(t["pr"]),int(t["loss"])))
                assert all(int(t[k])==v for k,v in computed.items())
        assert not outcomes
        fields=("losses cells cells_invalid cells_gain cells_loss cells_within cells_open "
                "original_gain rep_loss rep_gain pair one_gain one_clear new_gain requires_new "
                "paired_gain additional edges flips fresh paired_flip face_valid face_interaction face_opposed").split()
        total={k:sum(t[k] for t in by_pr.values()) for k in fields}
        coverage={k+"_prs":sum(t[k]>0 for t in by_pr.values()) for k in fields[2:]}
        expected={str(p):{k:v[k] for k in fields} for p,v in by_pr.items()}
        expected["all"]={**total,**coverage}
        for row in table("later_grid_summary"):
            if row["method"]==method and row["view"]=="primary":
                for k,v in expected.pop(row["pr"]).items():
                    assert int(row[k])==v, (row["pr"],k,row[k],v)
        assert not expected
        print(method,"paired endpoints",total["pair"],"one change to gain",total["one_gain"],
              "in",coverage["one_gain_prs"],"PRs, flips",total["flips"],"distinct scalar edges",total["edges"],
              "interactions",total["face_interaction"],"of",total["face_valid"])


if __name__=="__main__":
    audit()
