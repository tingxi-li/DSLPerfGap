"""Structural checks for interleaved whole-forward programs, independent of CUDA."""
from collections import Counter
from itertools import product
from math import isfinite

from . import mix_design as plan
from .graph_report import by
from .stats import data,flatten_hw

B=plan.B
BASE=("old","aa")
ARMS=plan.ARMS
STRICT=1e-4


def validity(m,x):
    a=x["pair"]
    b=x["reference"]
    if m=="resnet":
        return a["finite"] and a["strict"] and a["same_top1"]==a["predictions"]
    if m=="tiny":
        return b["finite"] and b["rel_l2"]<=.005
    if m=="qwen":
        return x["same_logits"] and all(y["passed"] and y["strict"] and y["finite"] and
            y["mass_error"]<=STRICT for y in (a,b))
    raise ValueError(m)


def checks(m,r,t,verify=validity):
    expected=set(product(range(plan.SETS),range(B),range(2),("before","last","after"),ARMS[:3]))
    assert len(t)==len(expected)
    for x in t:
        g,s,j,a=x["group"],x["slot"],x["endpoint"],x["arm"]
        expected.remove((g,s,j,x["stage"],a))
        good=verify(m,x)
        assert x["valid"]==good
        p=x["pair"]
        y=x["reference"]
        row=dict(model=m,pr=x["pr"],run=r,group=g,slot=s,endpoint=j,stage=x["stage"],arm=a,
                 valid=int(good),same_top1=x.get("same_top1",p.get("same_top1")),ref_top1=x.get("top1",y.get("same_top1")))
        for prefix,z in (("pair",p),("ref",y)):
            for k in ("exact","finite","strict","max_abs","rel_l2","tv_max","support_xor","mass_error"):
                row[prefix+"_"+k]=z.get(k)
        yield row
    assert not expected


def examine(z,records,log):
    timings=by(records,("shift",))
    assert len(log)==len(timings)==B
    for x in log:
        linked=timings[x["shift"],]
        wall=x["wall_s"]
        assert wall>0
        assert sum(sum(t["samples"].values()) for t in linked)/1e6<=wall*1.001
    for t,ref in zip(records,z,strict=True):
        assert t["inner"]==B and t["phase"]=="sequence"
        assert all(t[k]==v for k,v in ref.items())
        assert set(t["choice"])==set(t["samples"])==set(ARMS)
        assert list(t["samples"])==t["order"]
        assert all(isfinite(v) and v>0 for v in t["samples"].values())
        for a in ARMS:
            calls=t["choice"][a]
            assert len(calls)==B
            if a=="route":
                assert calls==["old" if phase else "new" for _,phase in t["sequence"]]
            else:
                assert calls==[a]*B
    for (k,style),q in by(records,("k","style")).items():
        assert {x["shift"] for x in q}==set(range(B)) and len(q)==B
        counts=Counter(i for t in q for i,u in t["sequence"] if u)
        assert all(counts[i]==k for i in range(B))


def parse(folder,m,r,smoke=False,design=plan,validator=validity):
    path=folder/f"{m}-{r}.jsonl.gz"
    z=data(path)
    assert z[0]["seed"]==design.seed(m,r)
    obs=by(z[1:-1],("kind",))
    assert all(t["model"]==m and t["run"]==r and t["pr"]==design.PR[m] for t in z[1:-1])
    cfg,=obs["configuration",]
    assert cfg["smoke"]==smoke and cfg["axis"]==design.AXIS[m] and tuple(cfg["values"])==design.VALUES[m]
    assert cfg["group_order"]==design.order(m,r)
    assert all(h["other"]==0 for h in flatten_hw(z))
    assert len(obs["end",])==1
    setup=obs["setup",]
    assert len(setup)==6*B and set((x["slot"],x["endpoint"],x["arm"]) for x in setup)==set(
        product(range(B),range(2),ARMS[:3]))
    assert all(x["group"]==cfg["group_order"][0] and x["phase"]=="sequence" for x in setup)
    raw=obs["resident",]
    assert [v["group"] for v in raw]==cfg["group_order"]==[v["group"] for v in obs["complete",]]
    assert all(v["constant"] for v in obs["complete",])
    inputs=[u for row in raw for u in row["inputs"]]
    assert len(set(inputs))==len(inputs)==B*plan.SETS
    for row in raw:
        assert {(x["slot"],x["endpoint"]) for x in row["data"]}==set(product(range(B),range(2)))
        assert all(len(y["sha"])==64 for y in row["data"])
    passed=list(checks(m,r,obs["check",],validator))
    if smoke:
        assert ("time",) not in obs and ("clock",) not in obs
        return passed,[],inputs
    times=obs["time",]
    assert len(times)==plan.SETS*B*len(plan.SHAPES)
    clocks=by(obs["clock",],("group",))
    gr=by(times,("group",))
    assert [g for (g,) in gr]==cfg["group_order"]
    for (group,),q in gr.items():
        examine(design.trials(m,r,group),q,clocks[group,])
    return passed,times,inputs
