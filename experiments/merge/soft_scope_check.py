"""Audit local outputs, graph signatures and all forward trials."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_check import check_time
from .bias_design import weights
from .build import RESULTS
from .flat_catalog import VERSION
from .framework_check import check_result,validate_manifest
from .shift_check import check
from .soft_scope_build import manifest
from .soft_scope_design import (ARMS,FRIEND,PHASES,REPS,TARGETS,CONTROL,images,seed,sites,validate,MODELS)
from .stats import data
from .vision_ops import imagesize
from .vtrace_check import valid_digest


def readback(t,phase):
    unit=phase=="full"
    tag="full" if unit else "local"
    names=[tag+"_"+a for a in ARMS]
    q=check_time(t,names,phase,None if unit else PHASES[phase],1,21 if unit else 31)
    return {k[len(tag)+1:]:v for k,v in q.items()}


def same(d,hashes):
    assert d=={a:hashes[a]==hashes[b] for a,b in {**CONTROL,**FRIEND}.items()}
    assert all(d[a] for a in CONTROL)


def job(model,r,folder,libs,patches):
    log=data(folder/f"{model}-{r}.jsonl.gz")
    env,h,ref=log[:3]
    assert env["seed"]==seed(model,r) and h["ids"]==images(r)
    assert h["model"]==model and h["kind"]=="model" and h["run"]==r and h["smoke"]==(r==3)
    assert h["corpus"]==CORPUS_HASH and h["timm"]==VERSION and h["weights"]==weights(model)
    assert h["config"]["input_size"]==[3,imagesize(model),imagesize(model)]
    assert h["libraries"]==libs and h["patches"]==patches and h["cudnn"]>0
    assert log[-2]["kind"]=="complete" and log[-2]["seconds"]>0
    stream=iter(log[3:-2])
    roster={z["site"]:z for z in sites(model)}
    assert ref["kind"]=="observed" and ref["logits"]==ref["repeat"] and ref["sites"]==list(roster)
    valid_digest(ref["image"])
    fixed=dict(model=model,run=r)

    def take(tag,**extra):
        return check(next(stream),tag,**fixed,**extra)

    local={}
    for _ in roster:
        t=take("site")
        j=t["site"]
        assert j not in local
        c=validate(roster[j],t["nodes"])
        assert t["config"]==c and t["input_hash"]==ref["tensors"][str(j)]["operand"]
        assert set(t["quality"])==set(t["outputs"])==set(ARMS)
        check_result(c,t["quality"],t["nodes"])
        same(t["same"],t["outputs"])
        times={}
        for __ in PHASES:
            if r!=3:
                z=take("time",site=j)
                phase=z["phase"]
                q=readback(z,phase)
                take("local",verified=True,site=j,phase=phase)
            else:
                phase=take("local",verified=True,site=j)["phase"]
                q={}
            assert phase in PHASES and phase not in times
            times[phase]=q
        local[j]=(t,times)
    outside=None
    arms=set()
    for _ in ARMS:
        t=take("network")
        a=t["arm"]
        assert a in ARMS and a not in arms
        arms.add(a)
        ss=Counter(dict(t["observed"]))
        src=Counter(json.dumps(node,sort_keys=True) for item,tm in local.values() for node in item["nodes"][a])
        assert src==dict(t["inside"]) and not src-ss
        assert ss.total()==t["nodes"] and (ss-src).total()==t["outside"]
        if outside is None:
            outside=ss-src
        assert outside==ss-src
    full={}
    for _ in range(1 if r==3 else REPS):
        t=take("check")
        j=t["request"]
        assert j not in full and 0<=j<REPS
        assert set(t["calls"])==set(t["stock"])==set(ARMS)
        assert set(t["hashes"])==set(ARMS)|{"stock"} and set(t["comparisons"])==set(TARGETS)
        same(t["same"],t["hashes"])
        for a,info in t["calls"].items():
            assert info["count"]==len(roster)
            assert set(info["failure"]+info["distribution"])<=set(roster)
            for ref1,measures in dict(t["comparisons"],stock=t["stock"]).items():
                assert set(measures)==set(ARMS)
                assert measures[a]["exact"]==(t["hashes"][a]==t["hashes"][ref1])
        z=readback(take("time",request=j),"full") if r!=3 else {}
        take("after",verified=True,request=j)
        valid_digest(t["image"])
        full[j]=t,z
    assert len({t["image"] for t,v in full.values()}|{ref["image"]})==1+len(full)
    assert not list(stream)
    return ref["image"],local,full


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--run",type=int,required=True)
    a=p.parse_args()
    image,local,full=job(a.model,a.run,a.folder,validate_manifest(RESULTS),manifest())
    eq=sum(int(t["same"]["padguard"]) for t,y in local.values())
    print("guard exact",eq,"/",len(local),"sites",len(full),"requests")
