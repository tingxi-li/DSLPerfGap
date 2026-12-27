"""Independently audit forward identities, numerical checks and graph replay."""
from collections import Counter
from pathlib import Path
import re

from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_check import check_time
from .bias_design import weights
from .build import RESULTS
from .flat_catalog import VERSION
from .framework_check import check_result,signature,validate,validate_manifest
from .framework_design import BASE
from .stats import data
from .vision_ops import imagesize
from .vtrace_design import (F,PHASES,check,config,indices,models,seed,sequence,settings,synthetic)


def valid_digest(v):
    assert re.fullmatch("[0-9a-f]{64}",v)


def observe(t,targets,dt,b):
    assert t["kind"]=="observed" and t["expected"]==len(targets)
    for name in ("image","logits","observed"):
        valid_digest(t[name])
    if t["stable"]:
        assert t["finite"] and t["logits"]==t["observed"]
    types="torch.float32" if dt==F else "torch.float16"
    ids=Counter()
    events={}
    wanted={(v["name"],v["ordinal"]):v for v,_ in targets}
    for e in t["events"]:
        op=e["name"]
        assert ids[op]==e["pos"] and 0<=e["mod"]<256
        ids[op]+=1
        selected=wanted.get((op,e["pos"]))
        if selected is None:
            assert e["site"]==-1 and e["status"]=="outside"
            continue
        assert e["site"]==selected["site"] and e["site"] not in events
        if e["status"]=="ok":
            from math import prod
            assert e["source"]==selected["source"] and e["op"]==selected["op"]
            assert len(e["shape"])==len(e["stride"])==e["axis"]+1
            assert e["shape"][-1]==selected["n"] and prod(e["shape"][:-1])==selected["m"]*b
            assert e["contiguous"] and e["dense"] and e["dtype"]==e["output"]==types
            assert e["eps"]==(1e-5 if selected["op"]=="layer" else None)
        else:
            assert e["status"] in ("source","dimensions","affine","promotion","dtype","strides","nonfinite")
        events[e["site"]]=e
    assert t["sites"]==sum(e["status"]=="ok" and t["stable"] for e in events.values())
    return events


def statuses(c,t):
    assert set(t["attempts"])==set(BASE) and t["guards"] and t["intact"]
    supported={k for k,v in t["attempts"].items() if not v}
    assert t["quality"].keys()==supported
    assert set(t["attempts"].values())<={0,1,9,701,-900}
    numeric=check_result(c,t["quality"],t.get("nodes"))
    signals={}
    for a in ("old","new"):
        v=t["quality"].get(a)
        if v:
            y=v["checks"]["y"]
            signals.update({a+"_"+k:v[k] for k in ("valid","conventional")})
            signals.update({a+"_"+k:y.get(k) for k in ("fraction","distribution","mass","relative")})
    if len(supported)<3:
        expect="unsupported" if -900 in t["attempts"].values() else "launch"
    elif not numeric:
        expect="numeric"
    elif not t["same"]:
        expect="duplicate"
    else:
        hashes=validate(c,t["nodes"])
        expect="ready" if all(t["graph"].values()) else "replay"
        assert set(t["graph"])=={"intact","guards","exact"}
        for a in ("old","new"):
            signals[a+"_path"]=hashes[a]
            signals[a+"_launch"]=signature(t["nodes"][a],True)
    assert t["status"]==expect
    return dict(status=expect,**signals)


def validate_trial(get,site,c,position,smoke,hashes,counts):
    tag=dict(site=site["site"],pr=c["pr"],position=position)
    t=get("trial",**tag)
    assert t["params"]==c and t["setup_s"]>=0
    reports=t["reports"]
    assert reports.keys()==hashes.keys()
    stats={x:statuses(c,u) for x,u in reports.items()}
    counts.update(x["status"] for x in stats.values())
    valid={k for k,v in stats.items() if v["status"]=="ready"}
    if len(valid)==2:
        for v in ("old_launch","new_launch"):
            assert stats["real"][v]==stats["control"][v]
    samples={}
    if not smoke and valid:
        for _ in PHASES:
            u=get("time",**tag)
            phase=u["phase"]
            assert phase not in samples
            arms={name+"_"+a for name in valid for a in BASE}
            samples[phase]=check_time(u,arms,phase,PHASES[phase],1,31)
            q=get("checked",**tag)
            assert q["phase"]==phase and q["valid"].keys()==valid
            assert all(set(f)=={"guards","intact","exact"} and all(f.values()) for f in q["valid"].values())
    last=get("finish",**tag)
    assert last["total_s"]>=t["setup_s"]
    for src,details in stats.items():
        times={k:{a:s[src+"_"+a] for a in BASE} for k,s in samples.items()} if src in valid else {}
        yield dict(input=src,**details,**hashes[src],setup=t["setup_s"],cost=last["total_s"]),times


def group(folder,model,r,libs):
    smoke=r==3
    records=data(folder/f"{model}-{r}.jsonl.gz")
    env,h=records[:2]
    assert env["seed"]==seed(model,r)
    assert h["kind"]=="model" and h["run"]==r and h["smoke"]==smoke and h["model"]==model
    assert h["libraries"]==libs and h["cudnn"]>0
    assert h["weights"]==weights(model) and h["timm"]==VERSION and h["pixels"]==imagesize(model)
    assert h["corpus"]==CORPUS_HASH and h["images"]==indices(r)
    assert h["config"]["input_size"]==[3,h["pixels"],h["pixels"]]
    body=iter(records[2:-2])
    counts=Counter()
    attempts=[]
    checks=[]
    for dt,b in settings(model,r):
        desc=dict(model=model,run=r,dtype=dt,batch=b)
        def get(kind,**kw):
            v=next(body)
            assert v["kind"]==kind and all(v[k]==z for k,z in {**desc,**kw}.items())
            return v
        targets=sequence(model,r,dt,b)
        trial=get("observed")
        special=model in ("g01p","g01n") and dt=="f16"
        assert trial["default_half"]==special==bool(trial["coordinates"]) and all(trial["coordinates"])
        events=observe(trial,targets,dt,b)
        for site,prs in targets:
            i=site["site"]
            e=events.get(i,{})
            reason=e.get("status","absent") if trial["stable"] else "prediction"
            src=["real","control"] if site["example"] else ["real"]
            header=dict(**desc,site=i,op=site["op"],m=site["m"]*b,n=site["n"],mod=e.get("mod"),
                        first=site["first"],example=site["example"],observed=reason)
            if reason!="ok":
                affected=len(src)*len(prs)
                assert get("missing",site=i)["affected"]==affected
                counts["missing"]+=affected
                for pr in prs:
                    attempts.extend((dict(**header,pr=pr,input=t,status="missing"),{}) for t in src)
                continue
            first=get("site",site=i)
            hashes=first["hashes"]
            assert first["synthetic"]==synthetic(site,r,dt,b) and first["prepare_s"]>=0
            assert set(hashes)==set(src)
            for entry in hashes.values():
                valid_digest(entry["x"])
                valid_digest(entry["parameters"])
            if len(src)==2:
                assert hashes["real"]["x"]!=hashes["control"]["x"]
                assert hashes["real"]["parameters"]==hashes["control"]["parameters"]
            for j,p in enumerate(prs):
                c=config(site,p,dt,b)
                for meta,times in validate_trial(get,site,c,j,smoke,hashes,counts):
                    attempts.append((dict(**header,pr=p,**meta),times))
            assert get("done_site",site=i)["elapsed"]>0
        end=get("complete_setting")
        checks.append(dict(**desc,default_half=int(special),coordinates=len(trial["coordinates"]),expected=len(targets),matched=trial["sites"],stable=int(trial["stable"]),
                           image=trial["image"],logits=trial["logits"],peak=end["peak"],
                           seconds=end["elapsed"],cudnn=h["cudnn"]))
    assert not list(body)
    assert records[-2]["kind"]=="complete" and records[-2]["statuses"]==counts
    assert len(attempts)==sum(counts.values())
    return attempts,checks


def panel(folder,r,root=RESULTS):
    check()
    libraries=validate_manifest(root)
    settings=[]
    trials=[]
    for k in models():
        work,status=group(folder,k,r,libraries)
        settings.extend(status)
        trials.extend(work)
    assert len(settings)==68 and len({t["cudnn"] for t in settings})==1
    assert len(trials)==15728
    assert Counter((v["input"],v["batch"]) for v,t in trials)=={
        ("real",1):11984,("real",16):1248,("control",1):1248,("control",16):1248}
    return trials,settings


def preflight(folder,root=RESULTS):
    work,status=panel(folder,3,root)
    print(len(status),"model settings",sum(t["matched"] for t in status),"matched sites",
          Counter(t["status"] for t,times in work))
