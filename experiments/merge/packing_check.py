"""Validate O2 schedules, static load assignments and exact checks without a device."""
import numpy as np

from .build import RESULTS
from .graph_report import by
from .lanes_check import manifest
from .packing_design import (ARMS,GRID,N,PATTERNS,ROUNDS,T,factorial,profiles,seed,sequence)
from .stats import data


def verify_setup(q,s):
    assert s["kind"]=="setup" and s["alignment"]==[0,0,0]
    assert s["same_as_old"]=={"old":True,"aa":True,"new":False} and s["checked_arguments"]==4
    nodes=s["nodes"]
    assert set(nodes)==set(ARMS) and nodes["aa"]==nodes["old"]
    for k in ARMS:
        op,=nodes[k]
        assert op["kind"]==op["shared"]==op["status"]==0
        assert op["block"]==[T,1,1] and op["grid"]==[GRID,1,1]
        assert "compute_cuda_kernel" in op["kernel"]
        assert op["kernel"]==nodes["old"][0]["kernel"]
        assert q["grid"]*q["threads"]==N


def timing(t):
    assert t["kind"]=="time" and t["prep"]=="evict" and t["wall_s"]>0
    assert len(t["order"])==ROUNDS and set(t["samples"])==set(PATTERNS)
    for row in t["order"]:
        assert len(row)==len(PATTERNS)*len(ARMS)
        assert sorted(z[0] for z in row[::3])==sorted(PATTERNS)
        for i in range(0,len(row),3):
            assert sorted(row[i:i+3])==sorted([row[i][0],a] for a in ARMS)
    values={}
    for name in PATTERNS:
        a=t["samples"][name]
        assert set(a)==set(ARMS)
        for arm in ARMS:
            v=np.asarray(a[arm],dtype=float)
            assert len(v)==ROUNDS and np.isfinite(v).all() and np.all(v>0)
            values[name,arm]=v
    return values


def read_case(items,q,pos,r,smoke):
    assert len(items)==(5 if smoke else 6)
    c,s,before,*middle,after,f=items
    assert all((t["pos"],t["index"],t["run"])==(pos,q["index"],r) for t in items)
    assert c["kind"]=="case" and c["q"]==q and f["kind"]=="finish" and f["elapsed"]>0
    assert c["assignments"]==profiles(q)
    verify_setup(q,s)
    for stage,t in (("before",before),("after",after)):
        assert t["kind"]=="check" and t["when"]==stage
        assert t["checks"]=={name+"/"+k:[True]*5 for name in PATTERNS for k in ARMS}
    if not smoke:
        return timing(middle[0])


def parse(folder,root,r,smoke=False):
    records=data(folder/f"masks-{r}.jsonl.gz")
    assert records[0]["seed"]==seed(r)
    cfg=records[1]
    assert cfg["kind"]=="configuration" and cfg["pr"]==43354
    assert cfg["builds"]==manifest(root)[43354] and (cfg["run"],cfg["smoke"])==(r,smoke)
    cases=sequence(r)
    assert records[-2]["kind"]=="complete" and records[-2]["n"]==len(cases)
    parts=by(records[2:-2],("pos",))
    assert list(parts)==[(i,) for i in range(len(cases))]
    for pos,q in enumerate(cases):
        content=parts[pos,]
        values=read_case(content,q,pos,r,smoke)
        yield q,content[0]["assignments"],values


def preflight(folder):
    z=list(parse(folder,RESULTS,0,True))
    assert len(z)==len(factorial())==26 and all(t is None for q,a,t in z)
    print("Assignments",len(z)*4,"exact checks",len(z)*4*len(ARMS)*2)
