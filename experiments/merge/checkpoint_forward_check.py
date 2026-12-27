"""K2e. Recompute the model and graph identities, allocation guards and schedules."""
from math import isfinite
from random import Random

from experiments.pilot.vision_assets import CORPUS_HASH
from .aten_check import manifest
from .build import HERE
from .checkpoint_forward_design import (ARMS,BLOCKS,LAYOUTS,coordinate,frame,layout,models,
                                        ordering,seed,verify_plans)
from .family_assets import info,resources
from .family_frame import selected
from .flat_assets import indices
from .flat_check import quality
from .flat_design import CHANGE,TOL
from .graph_report import by
from .review_fix_check import valid_hash
from .stats import data,flatten_hw


def shuffle(rng,g=ARMS):
    v=list(g)
    rng.shuffle(v)
    return v


def events(t,order,rng):
    assert t["kind"]=="time" and t["phase"]=="full" and t["inner"]==1 and not t["prep"]
    assert t["order"]==[shuffle(rng,order) for _ in range(BLOCKS)]
    for _ in range(3):
        shuffle(rng,order)
    raw=t["samples"]
    assert list(raw)==order and t["wall_s"]>0
    assert all(len(x)==BLOCKS and min(x)>0 and all(map(isfinite,x)) for x in raw.values())
    return raw


def graph(model,r,row,rng):
    assert row["kind"]=="graphs" and row["order"]==shuffle(rng)
    assert list(row["nodes"])==row["order"]
    plans=row["plans"]
    paths=verify_plans(model,plans,row["nodes"])
    assert paths==row["paths"]
    for arm in ARMS:
        nodes=row["nodes"][arm]
        m=layout(arm)
        assert nodes["nodes"]>0 and valid_hash(nodes["other"])
        yield dict(model=model,run=r,arm=arm,layout=m,sites=len(plans[m]),exposed=frame()[model][m],
                   **{k:int(v) for k,v in paths[arm].items()},**nodes)


def output(z,end,k,r,i,rng):
    assert z["kind"]=="output" and z["ids"]==indices(r,1)[i] and valid_hash(z["sha"])
    assert z["order"]==shuffle(rng) and z["exact"] and end["kind"]=="check" and end["exact"] and end["intact"]
    assert set(z["refs"])=={"native",*LAYOUTS} and set(z["hashes"])==set(z["checks"])==set(ARMS)
    assert all(valid_hash(h) for q in ("refs","hashes") for h in z[q].values())
    for a in ARMS:
        l=layout(a)
        v=z["checks"][a]
        assert set(v)=={"native","own","stock"}
        for item in v.values():
            quality(item,1)
        if a.endswith(("_aa","_old")):
            assert v["own"]["exact"]
            assert z["hashes"][a]==z["hashes"][l+"_old"]
        yield dict(model=k,run=r,request=i,image=z["ids"][0],input=z["sha"],arm=a,
                   output=z["hashes"][a],old=z["hashes"][l+"_old"],stock=z["refs"][l],
                   native=z["refs"]["native"],valid=int(all(q["accepted"] for q in v.values())),
                   exact=int(v["own"]["exact"]),strict=int(all(q["strict"] for q in v.values())),
                   old_top=v["own"]["prediction"],top=min(w["prediction"] for w in v.values()),
                   own_error=v["own"]["max_abs"],stock_error=v["stock"]["max_abs"],
                   native_error=v["native"]["max_abs"],relative=v["own"]["relative"])


def parse(root,folder,r,smoke=False):
    log=data(folder/f"files-{r}.jsonl.gz")
    assert log[0]["seed"]==seed(r) and all(not z["other"] for z in flatten_hw(log))
    cfg=log[1]
    assert cfg["kind"]=="configuration" and cfg["run"]==r and cfg["smoke"]==smoke
    assert cfg["builds"]==manifest(root)[CHANGE] and cfg["selection"]==frame()
    assert cfg["batch"]==1 and cfg["blocks"]==BLOCKS and cfg["corpus"]==CORPUS_HASH
    assert tuple(cfg["arms"])==ARMS and cfg["tolerance"]=={k:list(v) for k,v in TOL.items()}
    pins=dict(z.split("==") for z in (HERE/"environment.txt").read_text().splitlines())
    assert all(pins[k]==v for k,v in cfg["packages"].items())
    rng=Random(seed(r))
    runs=by(log[2:-2],("model",))
    assert list(runs)==[(x,) for x in models(r)]
    traces=[]
    checks=[]
    times=[]
    invalid=0
    for (k,),g in runs.items():
        assert all(z["batch"]==1 and z["run"]==r for z in g)
        cfg,z,*raw,finish=g
        assert cfg["kind"]=="model" and cfg["frame"]==selected()[k] and cfg["data"]==resources(k)
        assert cfg["info"]==info(k) and cfg["same_others"] and cfg["intact"] and cfg["record"]==coordinate(k)
        assert cfg["preprocess"]["input_size"]==[3]+[int(cfg["frame"]["pixels"])]*2
        traces.extend(graph(k,r,z,rng))
        series=[0] if smoke else ordering(k,r)
        rows=by(raw,("request",))
        assert list(rows)==[(i,) for i in series] and cfg["requests"]==series
        failed=[]
        for (i,),parts in rows.items():
            start,*middle,end=parts
            q=list(output(start,end,k,r,i,rng))
            checks.extend(q)
            ok=all(u["valid"] for u in q)
            assert ok==end["valid"]
            if not ok:
                failed.append(i)
            if not smoke:
                t,=middle
                values=events(t,z["order"],rng)
                times.append((dict(model=k,run=r,request=i,image=start["ids"][0],valid=int(ok)),values))
            else:
                assert not middle
        assert finish["kind"]=="end" and finish["failures"]==failed and finish["intact"] and finish["seconds"]>0
        invalid+=len(failed)
    assert log[-2]["kind"]=="complete" and log[-2]["failures"]==invalid
    return traces,checks,times
