"""K2c. Validate class selection, model identity and every paired observation."""
from collections import Counter
import json

import numpy as np

from experiments.pilot.vision_assets import CORPUS_HASH
from .aten_check import manifest
from .build import HERE
from .design import read
from .family_assets import info,resources,sites
from .family_design import ARMS,BLOCKS,ENDPOINTS,LAYOUTS,activation,order,seed,sequence,verify_graph
from .family_frame import selected,validate
from .flat_assets import BATCHES,REPS,indices
from .flat_check import quality
from .flat_design import CHANGE,TOL
from .graph_report import by
from .stats import data,interval,pair

AX=("model","batch")
MEASURES=("pr","aa","mix")


def candidates(dest):
    validate(dest)
    base=by(read(dest/"flat_potential.csv"),("arch",))
    for model,q in selected().items():
        z=info(model)
        rows=sites(model)
        origin={v["name"]:v for v in base[(q["arch"],)] if int(v["qualified"])}
        assert len(rows)==int(z["registered"])
        assert sum(int(x["exposed"]) for x in rows.values())==int(z["exposed"])
        assert all(int(r["ordinal"])==j and int(r["width"])%4==0 for j,r in enumerate(rows.values()))
        assert all(int(r["exposed"])==int(bool(int(r["gamma"])%4 or int(r["beta"])%4)) for r in rows.values())
        points=list(rows)==list(origin) and all(
            r["width"]==origin[k]["width"] and all(int(r[t])%4==int(origin[k][t])%4 for t in ("gamma","beta"))
            for k,r in rows.items())
        record=dict(**q,observed=z["parameters"],registered=z["registered"],actual=z["exposed"],
                    arrays=z["arrays"],matching_count=int(z["parameters"]==q["total"]),
                    offsets_match=int(points),memory=sum(int(v["size"]) for v in resources(model)))
        yield record


def trace(tag,nodes,plans):
    key=tag["model"]
    declared=sites(key)
    effects=verify_graph(nodes["nodes"],plans)
    assert effects==nodes["paths"]
    counts={}
    for layout,actual in plans.items():
        flags=Counter()
        for v in actual:
            expected=declared[v["name"]]
            assert len(v["shape"])==len(v["stride"]) and v["shape"][-1]==int(expected["width"])
            assert v["postmod"]==(v["mod"] if v["contiguous"] else 0)
            assert v["wmod"]==(int(expected["gamma"])%4 if layout=="packed" else 0)
            assert v["bmod"]==(int(expected["beta"])%4 if layout=="packed" else 0)
            flags[v["name"]]+=1
        counts[layout]=flags
    assert counts["native"]==counts["packed"]
    for x,y in zip(plans["native"],plans["packed"],strict=True):
        assert all(x[k]==y[k] for k in ("name","shape","stride","postmod"))
    for arm,e in effects.items():
        q=nodes["nodes"][arm]
        calls=plans[activation(arm)]
        yield dict(**tag,arm=arm,sites=len(declared),active=len(counts["native"]),
                   inactive=len(declared)-len(counts["native"]),
                   postmod=sum(bool(t["postmod"]) for t in calls),
                   observed=sum(bool(t["wmod"] or t["bmod"]) for t in calls),
                   **e,**q)


def numeric(start,finish,tag):
    assert start["kind"]=="output" and finish["kind"]=="check" and finish["intact"]
    b=tag["batch"]
    assert start["ids"]==indices(tag["run"],b)[tag["request"]] and len(start["sha"])==64
    assert set(start["checks"])==set(ARMS)
    assert set(start["references"])==set(LAYOUTS)
    assert set(start["hashes"])==set(ARMS)
    assert all(len(v)==64 for z in (start["hashes"],start["references"]) for v in z.values())
    assert all(set(v)==set(ARMS) and all(v.values()) for v in (start["before"],finish["after"]))
    quality(start["layout_check"],b)
    result=[]
    for arm,q in start["checks"].items():
        assert set(q)=={"own","stock","native"}
        for v in q.values():
            quality(v,b)
        if arm.endswith(("_old","_aa")):
            assert q["own"]["exact"]
            assert start["hashes"][arm]==start["hashes"][arm[0]+"_old"]
        result.append(dict(**tag,arm=arm,ids=json.dumps(start["ids"]),input=start["sha"],output=start["hashes"][arm],
                           exact=int(q["own"]["exact"]),stock=int(q["stock"]["exact"]),
                           native_exact=int(q["native"]["exact"]),stock_layout=int(start["layout_check"]["accepted"]),
                           valid=int(q["own"]["accepted"] and q["stock"]["accepted"]),
                           native=int(q["native"]["accepted"]),
                           strict=int(q["own"]["strict"] and q["stock"]["strict"]),
                           argmax=q["own"]["prediction"],stock_class=q["stock"]["prediction"],native_class=q["native"]["prediction"],
                           own_max=q["own"]["max_abs"],stock_max=q["stock"]["max_abs"],native_max=q["native"]["max_abs"],
                           relative=q["own"]["relative"]))
    assert finish["valid"]==all(z["valid"] and z["native"] for z in result)
    return result


def schedule(row):
    assert row["kind"]=="time" and row["phase"]=="full" and row["wall_s"]>0
    assert row["inner"]==1 and row["prep"] is None
    assert set(row["samples"])==set(ARMS)
    assert len(row["order"])==BLOCKS and all(sorted(v)==sorted(ARMS) for v in row["order"])
    assert all(len(z)==BLOCKS for z in row["samples"].values())
    return {a:np.array(x) for a,x in row["samples"].items()}


def interaction(s,variant):
    packed=s[{"pr":"p_new","mix":"p_mix","aa":"p_aa"}[variant]]-s["p_old"]
    native=s["n_aa" if variant=="aa" else "n_new"]-s["n_old"]
    return packed-native


def observations(t,tag):
    s=schedule(t)
    ratios={"n":pair(s["n_old"],s["n_aa"])["ratio"],"p":pair(s["p_old"],s["p_aa"])["ratio"]}
    events=[]
    for base,arm in ENDPOINTS:
        events.append(dict(**tag,base=base,arm=arm,aa_native=ratios["n"],aa_packed=ratios["p"],
                           **pair(s[base],s[arm])))
    tests=[]
    for v in MEASURES:
        delta,lo,hi=interval(interaction(s,v))
        tests.append(dict(**tag,contrast=v,delta=delta,lo=lo,hi=hi,
                          aa_native=ratios["n"],aa_packed=ratios["p"]))
    return events,tests


def parse(path,key,r,builds,smoke=False):
    rows=data(path)
    assert rows[0]["seed"]==seed(key,r)
    cfg,last=rows[1],rows[-2]
    assert cfg["kind"]=="configuration" and cfg["definition"]==selected()[key] and cfg["record"]==info(key)
    assert cfg["corpus"]==CORPUS_HASH and cfg["resources"]==resources(key) and cfg["builds"]==builds
    assert cfg["tolerance"]=={k:list(v) for k,v in TOL.items()}
    assert cfg["preprocess"]["input_size"]==[3,*([int(selected()[key]["pixels"])]*2)]
    pins=dict(z.split("==") for z in (HERE/"environment.txt").read_text().splitlines())
    assert all(pins[k]==v for k,v in cfg["packages"].items())
    assert (cfg["model"],cfg["run"],cfg["smoke"])==(key,r,smoke)
    assert last["kind"]=="complete" and last["n"]==len(BATCHES)
    batches=by(rows[2:-2],("batch",))
    assert list(batches)==[(b,) for b in order(key,r)]
    traces,accuracy,measured,deltas=[],[],[],[]
    failures=0
    for (b,),g in batches.items():
        assert all(q["model"]==key and q["run"]==r for q in g)
        tag=dict(model=key,batch=b,run=r)
        first,setup,end=g[0],g[1],g[-1]
        assert (first["kind"],setup["kind"],end["kind"])==("traces","capture","end")
        assert end["intact"] and end["elapsed"]>0
        traces.extend(trace(tag,setup,first["plan"]))
        cells=by(g[2:-1],("request",))
        series=[0] if smoke else sequence(key,r,b)
        assert first["requests"]==series and list(cells)==[(i,) for i in series]
        errors=[]
        for (i,),part in cells.items():
            ask=dict(**tag,request=i)
            assert len(part)==(2 if smoke else 3)
            accuracy.extend(numeric(part[0],part[-1],ask))
            if not part[-1]["valid"]:
                errors.append(i)
            if not smoke:
                events,tests=observations(part[1],ask)
                measured.extend(events)
                deltas.extend(tests)
        assert errors==end["failures"]
        failures+=len(errors)
    assert failures==last["failures"]
    return traces,accuracy,measured,deltas
