"""Validate the factorial measurements and match them to the original experiment."""
from collections import Counter
from math import isfinite

from .build import RESULTS
from .clock_design import (ARMS,COUNT,CYCLES,SETTINGS,SHAPES,TASK,path,schedule,seed,work)
from .clock_inputs import cells
from .graph_report import by
from .stats import data


def quality(p,i):
    checks=[v[k] for v in i["local"] for k in ("pair","old","new")]
    return (i["duplicate"]["exact"] and i["pair"]["finite"] and
            all(d["finite"] and d["rel_l2"]<=.005 for d in checks) and
            (i["pair"]["rel_l2"]<=.02 if p==1949 else i["pair"]["exact"] and
             all(v["pair"]["exact"] for v in i["local"])))


def match(q,config,prior):
    first=prior[1]
    assert all(prior[0][k]==q[k] for k in ("packages","gpu","driver","cuda","nvcc"))
    assert config["weights"]==first["metadata"] and config["libraries"]==first["libraries"]
    assert config["archive"]==first["archive"]


def check_block(row,order):
    assert row["order"]==order and len(row["samples"])==len(order)
    for (wait,_,_),q in zip(order,row["samples"],strict=True):
        for tag in ("wall","event","submit"):
            assert isfinite(q[tag]) and q[tag]>0
        assert q["wall"]>=q["submit"]
        assert type(q["pending"]) is bool if wait=="lead" else q["pending"] is None
        assert type(q["exact"]) is bool


def read(folder,p,m,r,root=RESULTS):
    assert (p,m) in SETTINGS
    raw=data(path(folder,p,m,r))
    assert all(t["hw"]["other"]==0 for t in raw if "hw" in t)
    assert raw[0]["seed"]==seed(p,m,r)
    assert raw[1]["kind"]=="configuration" and raw[1]["smoke"]==(r==3)
    assert raw[1]["task"]==TASK and raw[1]["cycles"]==CYCLES and raw[1]["ids"]==cells(r)
    assert raw[2]["kind"]=="packed" and raw[2]["equal"] and raw[2]["n"]==COUNT[m]
    prior=data(root/"bnb_scope"/f"{p}-{m}-0.jsonl.gz")
    match(raw[0],raw[1],prior)
    trace={max(t["batch"],t["size"]):t for t in prior if t["kind"]=="trace"}
    assert all([v[k] for k in ("pr","model","run")]==[p,m,r] for v in raw[1:])
    parts=by(raw[3:-1],("shape",))
    assert [h for h, in parts]==work(p,m,r)
    out={}
    for h in SHAPES:
        rec=parts[h,]
        plan=schedule(p,m,r,h)
        assert rec[0]["kind"]=="trace"
        assert all(rec[0][k]==trace[h][k] for k in ("signatures","order"))
        assert sorted(t["arm"] for t in rec[1:4])==sorted(ARMS)
        assert all(t["kind"]=="setup" and t["phase"]=="full" for t in rec[1:4])
        assert rec[-1]["kind"]=="complete" and rec[-1]["peak_bytes"]>0
        wanted=[x["sites"][0] for x in rec[0]["signatures"]]
        req=by(rec[4:-1],("request",))
        assert [j for j, in req]==list(range(len(plan)))
        for j,o in enumerate(plan):
            validation,*blocks=req[j,]
            assert validation["kind"]=="validation"
            assert [v["site"] for v in validation["local"]]==wanted
            assert validation["predictions"]==(1 if h==128 else h)
            assert 0<=validation["same_top1"]<=validation["predictions"]
            for k,(b,order) in enumerate(zip(blocks,o,strict=True)):
                assert b["kind"]=="block" and b["block"]==k
                check_block(b,order)
            out[h,j]=(validation,blocks)
    return out


def health(p,mapping):
    numerical=sum(not quality(p,v) for v,_ in mapping.values())
    samples=[a for _,blocks in mapping.values() for b in blocks for a in b["samples"]]
    mismatch=sum(not a["exact"] for a in samples)
    pending=Counter(a["pending"] for a in samples)
    return numerical,mismatch,pending[True],pending[False]+pending[True]
