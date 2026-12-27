"""Offline agreement of deployment decisions with the isolated process-zero observations."""
from hashlib import sha256
import re
from statistics import median

from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_build import manifest
from .bias_design import (CACHED,LOCAL,PREP,assignments,dtype_order,indices,
                          priorities,seed,site_order,sites,weights)
from .bias_nodes import local_checks
from .build import RESULTS
from .flat_catalog import VERSION
from .stats import data
from .vision_ops import imagesize


def header(raw,key,r,phase,smoke,root=RESULTS):
    env,meta=raw[:2]
    assert env["seed"]==seed(key,r,phase)
    assert meta["kind"]=="model" and meta["key"]==key and meta["run"]==r and meta["smoke"]==smoke
    assert meta["corpus"]==CORPUS_HASH and meta["pixels"]==imagesize(key) and meta["timm"]==VERSION
    assert meta["weights"]==weights(key) and meta["ids"]==indices(r)
    assert meta["builds"]==manifest(root)
    assert meta["cache"]==(key in CACHED) and meta["sites"]==sites(key)
    assert raw[-2]["kind"]=="complete"


def check_time(t,names,phase,prep,n,blocks):
    import math
    assert t["phase"]==phase and t["kind"]=="time" and set(t["samples"])==set(names)
    assert t["inner"]==1 and t["prep"]==prep and t.get("calls",1)==n
    assert len(t["order"])==blocks and all(sorted(row)==sorted(names) for row in t["order"])
    for seq in t["samples"].values():
        assert len(seq)==blocks and all(math.isfinite(v) and v>0 for v in seq)
    return {a:[v/n for v in values] for a,values in t["samples"].items()}


def local_case(c,bag,smoke):
    rec,*body,end=bag
    assert rec["kind"]=="site" and rec["call"]==c
    assert end["kind"]=="finish" and end["elapsed"]>0
    assert [v["kind"] for v in body]==["check"]*3+["setup"]+["time","check"]*(0 if smoke else 2)
    setups=body[3]
    d=local_checks(c,setups["traces"])
    checks=[]
    times={}
    for t in body:
        if t["kind"]=="time":
            phase=t["phase"]
            assert phase not in times
            prep,n=PREP[phase]
            times[phase]=check_time(t,LOCAL,phase,prep,n,31)
        if t["kind"]=="check":
            assert t["same"] and t["guards"] and set(t["match"])==set(LOCAL) and all(t["match"].values())
            checks.append(t["stage"])
    assert checks[0]=="direct" and sorted(checks[1:3])==["capture_cold","capture_eight"]
    assert checks[3:]==["finish_"+p for p in times]
    return dict(nodes=setups["traces"]["cold"],descriptor=d,hashes=rec["hashes"],times=times,elapsed=end["elapsed"])


def get_local(key,r,smoke=False,folder=None,root=RESULTS):
    path=(folder if folder else root/"bias_local")/f"{key}-{r}.jsonl.gz"
    raw=data(path)
    header(raw,key,r,"local",smoke,root)
    assert raw[-2]["sites"]==len(sites(key))
    body=iter(raw[2:-2])
    values={}
    count=6 if smoke else 10
    for dtype in dtype_order(key,r,"local"):
        z=next(body)
        assert z["kind"]=="observed" and z["dtype"]==dtype and z["run"]==r and z["model"]==key
        assert z["initial"]==len(sites(key))==len(z["hashes"]) and z["shape"]==[1,1000]
        assert z["warm"]==(0 if key in CACHED else len(sites(key)))
        entries={}
        for j,i in enumerate(site_order(key,r,dtype)):
            seq=[next(body) for _ in range(count)]
            assert all(t["model"]==key and t["dtype"]==dtype and t["site"]==i and t["pos"]==j and
                       t["run"]==r for t in seq)
            out=local_case(sites(key)[i],seq,smoke)
            h=out["hashes"]
            assert h==z["hashes"][i] and set(h)=={"table","ids","target"}
            assert all(re.fullmatch("[a-f0-9]{64}",v) for v in h.values())
            entries[i]=out
        values[dtype]=[entries[i] for i in range(len(sites(key)))]
    assert not list(body)
    return values


def decisions(key,dtype,obs):
    calls=sites(key)
    assert len(calls)==len(obs)
    ratios={}
    for j in priorities(calls)["first"]:
        t=obs[j]["times"]["cold"]
        ratios[j]=float(median(y/x for x,y in zip(t["old"],t["new"],strict=True)))
    return dict(model=key,dtype=dtype,ratios={str(j):v for j,v in ratios.items()},plans=assignments(calls,ratios))


def plans(key,root=RESULTS):
    # No model timing, later seeds, hot measurements or second representative.
    observation=get_local(key,0,root=root)
    path=root/"bias_local"/f"{key}-0.jsonl.gz"
    return sha256(path.read_bytes()).hexdigest(),{t:decisions(key,t,v) for t,v in observation.items()},observation
