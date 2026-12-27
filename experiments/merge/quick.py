"""Repeat the admission and budget analyses using the external QUICK_WORKLOADS list."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
import json
from math import comb
import numpy as np

from .analyze import DEFAULT
from .build import HERE, ENTRIES, entries
from .design import ACTIVE, read
from .policies import first_alarms, uniform_count, METRICS, POLICIES
from .robustness import multiple
from .stats import write_csv

QUICK=HERE/"quick.csv"


def extract():
    from experiments.pilot.assets import REV,digest
    from experiments.pilot.common import load_py
    published={(int(c["id"]),int(c["index"])):c for c in read(HERE/"workloads.csv")}
    for i in sorted(ACTIVE):
        path=ENTRIES/entries()[i]/"infra.py"
        src=load_py(f"quick_{i}",path)
        matched=[]
        for rank,q in enumerate(src.QUICK_WORKLOADS,1):
            j,=[k for k,w in enumerate(src.FULL_WORKLOADS) if q==w]
            archived=published[i,j]
            assert json.dumps(asdict(q),sort_keys=True,default=str,separators=(",",":"))==archived["params"]
            assert q.name==archived["name"] and j not in matched
            matched.append(j)
            yield dict(id=i,position=rank,index=j,name=q.name,revision=REV,infra=digest(path))
        assert matched


def subsets(rows):
    for label in ("new","short","pilot","released"):
        target = [r for r in rows if label in ("released",r["series"])]
        assert target
        yield label,target


def gate(p, cells, ids):
    flags = [dict(documented=int(k in ids),harmed=int(c["harmed"]),
                  **{f"ratio{i}":float(c[f"ratio{i}"]) for i in range(3)}) for k,c in cells.items()]
    return dict(series=p["series"], dev_inside=int(int(p["dev_index"]) in ids),
                **multiple(p,flags))


def allocate(p, cells, ids):
    targets={k:c for k,c in cells.items() if not int(c["dev"])}
    positions=sorted(targets)
    matched=[k for k in ids if k in targets]
    n,k=len(positions),len(matched)
    assert n and n==int(p["n_held"])
    alarm=[int(targets[j]["alarm"]) for j in positions]
    label=[int(targets[j]["harmed"]) for j in positions]
    cost=[float(targets[j]["seconds0"]) for j in positions]
    assert int(any(label))==int(p["harm"])
    for method in ("quick",*POLICIES):
        if method=="uniform":
            z=uniform_count(alarm,label,cost,k)
            covered=1-comb(n-sum(label),k)/comb(n,k)
            order=[]
        else:
            order=(matched if method=="quick" else sorted(positions,key=lambda j:int(targets[j][method]))[:k])
            assert len(order)==k
            seq=[positions.index(j) for j in order]
            covered=int(any(label[j] for j in seq))
            z=first_alarms(np.array([seq],dtype=int),alarm,label,cost,"queries",k)
        yield dict(series=p["series"],id=p["id"],pr=p["pr"],url=p["url"],eligible=n,
                   truth=int(p["harm"]),policy=method,scheduled=k,covered=covered,
                   order=" ".join(map(str,order)),**z)


def budget_summary(rows):
    for sample,group in subsets(rows):
        for method in ("quick",*POLICIES):
            sel=[r for r in group if r["policy"]==method]
            yield dict(subset=sample,policy=method,admitted=len(sel),positive=sum(r["truth"] for r in sel),
                       eligible=sum(r["eligible"] for r in sel),scheduled=sum(r["scheduled"] for r in sel),
                       no_budget=sum(r["scheduled"]==0 for r in sel),
                       **{metric:sum(r[metric] for r in sel) for metric in ("covered",*METRICS)})


def gate_summary(rows):
    for sample,group in subsets(rows):
        for rule in ("gate0","stable"):
            keep=[r for r in group if r[rule]]
            test=[r for r in keep if r["any_other"]]
            yield dict(subset=sample,rule=rule,n=len(group),passed=len(keep),testable=len(test),
                       outside=sum(r["n_other"] for r in test),
                       confirmed=sum(r["held_pos"]>0 for r in test),hits=sum(r["held_pos"] for r in test),
                       in_gate=sum(r["in_gate"]>0 for r in keep),
                       missed=" ".join(r["pr"] for r in test if r["held_pos"]>0))


def main(dest=DEFAULT):
    grid, ranks = defaultdict(dict),defaultdict(list)
    for cell in read(dest/"pairs.csv"):
        if cell["study"]=="cohort":
            grid[cell["id"]][int(cell["index"])]=cell
    for r in read(QUICK):
        i,j=r["id"],int(r["index"])
        assert int(r["position"])==len(ranks[i])+1
        assert j not in ranks[i] and grid[i][j]["name"]==r["name"]
        ranks[i].append(j)
    assert grid.keys()==ranks.keys() and len(grid)==60
    gates, rows=[],[]
    for p in read(dest/"prs.csv"):
        if p["study"]=="cohort":
            i=p["id"]
            assert int(p["complete"]) and len(grid[i])==int(p["n"])
            gates.append(gate(p,grid[i],ranks[i]))
            if int(p["primary"]):
                rows.extend(allocate(p,grid[i],ranks[i]))
    totals=list(budget_summary(rows))
    extras=list(gate_summary(gates))
    for name,table in (("prs",rows),("gates",gates),("summary",totals),("tests",extras)):
        write_csv(dest/f"quick_{name}.csv",table)
    for x in totals:
        if x["subset"] in ("new","released"):
            print(x["subset"],x["policy"],x["scheduled"],*(round(x[k],3)
                  for k in ("covered","hit","located","false","seconds")))
    for g in extras:
        print(g["subset"],g["rule"],g["n"],g["passed"],g["testable"],g["confirmed"],g["missed"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--extract",action="store_true")
    args=p.parse_args()
    if args.extract:
        matches=list(extract())
        if QUICK.exists():
            assert [{k:str(v) for k,v in r.items()} for r in matches]==read(QUICK)
        else:
            write_csv(QUICK,matches)
    else:
        main()
