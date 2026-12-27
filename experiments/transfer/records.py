"""Offline checks of completeness, plans, graph metadata, numerical results and traces."""
import gzip
import json
from math import isfinite

import numpy as np

from . import layout
from .build import verify_plan
from .design import (BLOCKS, BY_CASE, CASES, HERE, RESULTS, ROUNDS, SCOPES, SMOKE, arms, order,
                     read, seed, sha, spec)

OLD = HERE.parent/"merge"/"results"/"tables"
TABLES = RESULTS/"tables"


def previous():
    main=read(OLD/"change_index.csv")
    assert len(main)==174 and sum(int(r["admitted"]) for r in main)==125
    old={r["repository"].casefold() for r in main} | {"pytorch/fbgemm"}
    joined={k:r for k in CASES for r in main if BY_CASE[k]["url"].casefold()==r["url"].casefold()}
    assert set(joined)=={"flash"} and joined["flash"]["revision"]==BY_CASE["flash"]["landing"]
    return old,joined


def identity(k):
    meta=BY_CASE[k]
    return dict(case=k, family=meta["family"], stratum=meta["stratum"], repo=meta["repo"],
                pr=meta["pr"], extra=int(k not in OVERLAP),fresh=int(meta["repo"].casefold() not in PREVIOUS))


PREVIOUS,OVERLAP=previous()


def files(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(row) for row in f]


def raw(k,r,base):
    return base/f"{k}-{r}.jsonl.gz"


def validate_record(k,r,base):
    target=raw(k,r,base)
    value=files(target)
    env,setup,*parts,done=value
    assert [v["kind"] for v in [env,setup,done]]==["env","setup","done"]
    assert env["seed"]==seed(k,r) and setup["case"]==k and setup["round"]==r
    assert setup["preflight"]==(None if r==SMOKE else sha(raw(k,SMOKE,base)))
    assert env["gpu"]=="NVIDIA A100-SXM4-40GB" and setup["sm_count"]==108
    assert all(z["hw"]["other"]==0 for z in (env,done))
    assert all(x["s"]<=y["s"] for x,y in zip(value,value[1:]))
    for name,h in env["digest"].items():
        src=[directory/name for directory in [HERE,HERE.parent/"pilot",HERE.parent/"merge"]]
        # design.py exists in two packages. The transfer module takes priority.
        p=next(file for file in src if file.is_file())
        assert sha(p)==h, (k,r,p)
    assert set(v["kind"] for v in parts)<={"input","test","trace","time"}
    settings=spec(k)
    inputs={x["config"]["index"]:x for x in parts if x["kind"]=="input"}
    assert len(inputs)==len(settings)==sum(x["kind"]=="input" for x in parts)
    phases=["capture"]+([] if r==SMOKE else ["after_"+s for s in SCOPES])
    tests={}
    probes={}
    timings={}
    for t in settings:
        i=t["index"]
        meta=inputs[i]
        assert t==meta["config"] and meta["seed"]==seed(k,r)+28933*i
        assert meta["rewind"]=={"scx":[1],"tona":[6]}.get(k,[])
        assert all((not y or len(y)==64) for z in meta["tensors"] for y in [z["initial"],z["gold"]])
        for a in arms(k,t["panel"]):
            for phase in phases:
                tests[i,a,phase]=None
            if layout.needed(t,a):
                tests[i,a,"probe"]=None
                probes[i,a]=None
    stages={}
    max_abs=max_rel=0
    for x in parts:
        kind=x["kind"]
        if kind in ("test","trace"):
            i,a=x["index"],x["arm"]
            t=settings[i]
        if kind=="test":
            phase=x["phase"]
            assert tests[i,a,phase] is None
            assert x["guards"] and x["intact"] and x["valid"]
            assert {str(j) for j,u in enumerate(inputs[i]["tensors"]) if u["gold"]}==set(x["scores"])
            for key,v in x["scores"].items():
                u=inputs[i]["tensors"][int(key)]
                assert v["ok"] and isfinite(v["max_abs"]) and 0<=v["rel_l2"]
                assert v["exact"]==(v["max_abs"]==0)
                assert v["exact"] if u["discrete"] else v["rel_l2"]<=(0.01 if u["dtype"]=="torch.bfloat16" else 1e-4)
                max_abs=max(max_abs,v["max_abs"])
                max_rel=max(max_rel,v["rel_l2"])
            tests[i,a,phase]=x["scores"]
            if phase=="capture":
                stages[i,a]=layout.confirm_graph(t,a,x["nodes"])
        if kind=="trace":
            assert probes[i,a] is None
            old=layout.inspect(t,a,layout.unpack(x["raw"]))
            assert all(x[field]==v for field,v in old.items())
            probes[i,a]=old
        if kind=="time":
            phase=x["phase"]
            assert phase in SCOPES and phase not in timings and x["order"]==order(k,r,phase)
            names={f"{i}:{a}" for i,a in stages}
            assert set(x["samples"])==names and len(x["order"])==BLOCKS
            assert all(len(row)==len(names) and set(row)==names for row in x["order"])
            assert all(len(v)==BLOCKS and all(isfinite(y) and y>0 for y in v) for v in x["samples"].values())
            for s in (x["hw_begin"],x["hw"]):
                assert (s["sm"],s["mem"],s["other"])==(1215,1215,0)
            timings[phase]=x
    assert set(timings)==(set() if r==SMOKE else set(SCOPES))
    assert all(probes.values()) and all(tests.values())
    for t in settings:
        i=t["index"]
        assert stages[i,"old"]==stages[i,"aa"]
        assert len({stages[i,a] for a in arms(k,t["panel"]) if layout.binding(a)[0]==3})<=1
        for a in arms(k,t["panel"]):
            if a=="aa":
                assert tests[i,a,"capture"]==tests[i,"old","capture"]
            assert all(tests[i,a,z]==tests[i,a,"capture"] for z in phases)
    summary=dict(**identity(k), process=r, commit=env["git"], gpu=env["gpu"], driver=env["driver"],
                 toolkit=env["nvcc"], cuda=env["cuda"], python=env["python"], torch=env["packages"]["torch"],
                 settings=len(inputs),graphs=len(stages),probes=len(probes),checks=len(tests),
                 samples=len(stages)*BLOCKS*len(timings), max_abs=max_abs, max_relative_L2=max_rel,
                 bytes_peak=done["allocated"], duration=done["s"], source=setup["build"]["files"]["operator.cu"],
                 binary=setup["build"]["files"]["timer.so"], raw_sha=sha(target))
    for scope,x in timings.items():
        summary[scope+"_wall"]=x["wall_s"]
        for pos in ("hw_begin","hw"):
            for key,val in x[pos].items():
                summary[f"{scope}_{pos}_{key}"]=val
    return env,setup["build"],summary,inputs,stages,probes,timings


def collect(base=RESULTS/"raw"):
    verify_plan()
    assert set(base.glob("*.jsonl.gz"))=={raw(k,r,base) for k in CASES for r in (*ROUNDS,SMOKE)}
    archives=[]
    traces=[]
    timings={}
    marks={}
    configs={}
    for k in CASES:
        fixed=None
        for r in (*ROUNDS,SMOKE):
            env,build,rec,inputs,stages,probes,results=validate_record(k,r,base)
            frozen=({key:env[key] for key in ("gpu","driver","digest","packages","nvcc","python","cuda")},build,stages)
            assert fixed is None or fixed==frozen
            fixed=frozen
            archives.append(rec)
            for (i,a),v in sorted(probes.items()):
                cfg=layout.expected(spec(k)[i],a)
                row=dict(**spec(k)[i],arm=a,process=r,**v,slot=cfg["slot"],width=cfg["width"],
                         kernel=stages[i,a],threads=np.prod(cfg["block"]),launched=np.prod(cfg["grid"]))
                traces.append(row)
                marks[k,r,i,a]=row
            for scope,x in results.items():
                for key,series in x["samples"].items():
                    i,a=key.split(":")
                    timings[k,r,scope,int(i),a]=np.array(series)
            for t in spec(k):
                i=t["index"]
                assert inputs[i]["seed"] not in configs
                configs[inputs[i]["seed"]]=k,r,i
    assert sum(x["graphs"] for x in archives)==1349*4
    assert sum(x["probes"] for x in archives)==926*4
    assert sum(x["checks"] for x in archives)==4*2275+6*1349
    assert sum(x["samples"] for x in archives)==1349*31*2*3
    return archives,traces,timings,marks
