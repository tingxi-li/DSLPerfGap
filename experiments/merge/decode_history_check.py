"""D4. Match measured records to the git ledger and reconstruct every order on CPU."""
from hashlib import sha256
from math import isfinite,prod
from random import Random

import numpy as np

from .decode_history_design import (ARMS,BLOCKS,HISTORY,LAYERS,MENU,PHASES,SEED,
                                    copies,describe,geometry,schedule,seed,side)
from .decode_history_source import FILE,GIST,GIST_DIGEST,audit
from .design import read
from .graph_report import by
from .review_fix_check import METADATA,shape,shuffled,valid_hash
from .split_grid_check import history
from .stats import data,flatten_hw


def arrays(t,c,sm,d2):
    assert t["spec"]==describe(c,sm)
    q=t["inputs"]
    refs=t["reference"]
    assert all(valid_hash(s) for s in refs)
    if c.mode=="published":
        count=c.batch*c.length
        assert q["pool"]==count+1 and q["scale"]==c.dimensions[2]**-.5
        assert q["splits"]==[c.requested(sm)]*c.batch and q["seed"]==SEED
        assert q["index_width"]==8 and q["index"]==sha256(np.arange(1,count+1,dtype="<i8").tobytes()).hexdigest()
        assert q["indptr"]==sha256((np.arange(c.batch+1,dtype="<i4")*c.length).tobytes()).hexdigest()
        assert len(q["samples"])==len(refs)==LAYERS and valid_hash(q["q"])
        assert len({h for r in q["samples"] for h in r if valid_hash(h)})==LAYERS*2
    else:
        shape(c,sm,q)
        assert {k:v for k,v in q.items() if k!="splits"}==d2[c.key]
        assert refs==[q["reference"]]
    return q,refs


def launches(u,c,sm,a):
    cfg=geometry(c,sm,a)
    layers=describe(c,sm)["layers"]
    first,second=u["first"],u["second"]
    assert first["grid"]==[c.batch,c.tiles,cfg["width"]]
    assert first["stride"]==cfg["stride"] and not first["dynamic"]
    # Orientation use would require a different compilation target from the A100.
    assert not first["orientation"] and not second["orientation"]
    assert second["grid"]==[c.batch,c.dimensions[0]]
    assert second["stride"]==0 and int(second["dynamic"])==cfg["early"]
    expected=dict(first=("_fwd_grouped_kernel_stage1",first),second=("_fwd_kernel_stage2",second))
    assert set(u["traces"])==set(PHASES)
    for ph,trace in u["traces"].items():
        assert len(trace)==layers*(2 if ph=="both" else 1)
        for k,(word,meta) in expected.items():
            subset=[z for z in trace if word in z["kernel"]]
            assert len(subset)==(0 if k=="second" and ph=="stage1" else layers)
            assert valid_hash(meta["cubin"]) and meta["spills"]>=0 and meta["regs"]>0
            assert meta["smem"]>=0 and meta["loops"]>=0 and meta["warps"]>0
            for t in subset:
                assert t["kind"]==t["status"]==0 and t["shared"]==meta["smem"]
                assert t["grid"]==meta["grid"]+([1] if k=="second" else [])
                assert prod(t["block"])==32*meta["warps"]
    for f in ("cubin","regs","spills","loops","smem","warps"):
        cfg["first_"+f]=first[f]
        cfg["second_"+f]=second[f]
    return cfg


def capture(z,c,sm,r,rng,d2,refs):
    seq=list(ARMS)
    rng.shuffle(seq)
    assert z["order"]==seq
    records=z["results"]
    assert list(records)==seq
    ok=True
    result=[]
    for a in ARMS:
        u=records[a]
        fields=launches(u,c,sm,a)
        assert len(u["layers"])==len(refs)
        if a!=side(a):
            assert u["first"]==records[side(a)]["first"] and u["second"]==records[side(a)]["second"]
        for i,t in enumerate(u["layers"]):
            assert valid_hash(t["output"]) and len(t["partial"])==2 and valid_hash(t["partial"][0])
            assert valid_hash(t["partial"][1])
            parent=records["parent"]["layers"][i]
            prior=records["orientation"]["layers"][i]
            landed=records["landed"]["layers"][i]
            if c.mode!="published" and a in ("parent","landed"):
                main=d2[c.key,"base" if a=="parent" else "fixed"]
                assert t["output"]==main["output"] and t["partial"]==main["intermediate"]
            if a!=side(a):
                assert t==records[side(a)]["layers"][i]
            for tag in ("reference","old","previous"):
                d=t[tag]
                size=c.batch*c.dimensions[0]*c.dimensions[-1]
                assert 0<=d["bad"]<=d["changed"]<=size
                if d["finite"]:
                    assert 0<=d["max_abs"] and isfinite(d["max_abs"]) and isfinite(d["l2"])
                    assert (d["max_abs"]==0)==(d["changed"]==0)
                else:
                    assert d["bad"]==size
            assert t["output"]!=parent["output"] or t["old"]["changed"]==0
            assert t["output"]!=prior["output"] or t["previous"]["changed"]==0
            good=not (t["reference"]["bad"] or t["old"]["bad"])
            ok=ok and good
            result.append(dict(case=c.key,arm=a,run=r,layer=i,batch=c.batch,mode=c.mode,mla=int(c.mla),
                               length=c.length,sm=sm,cache=getattr(c,"cache","bf16"),**fields,
                               output=t["output"],partial_output=t["partial"][0],partial_lse=t["partial"][1],
                               reference=refs[i],reference_bad=t["reference"]["bad"],
                               reference_max=t["reference"]["max_abs"],reference_l2=t["reference"]["l2"],
                               changed=t["old"]["changed"],changed_prior=t["previous"]["changed"],
                               parent_partials=int(parent["partial"]==t["partial"]),
                               prior_partials=int(prior["partial"]==t["partial"]),
                               landed_partials=int(landed["partial"]==t["partial"]),numeric=int(good)))
    return result,ok


def verify(t,c,rng,phase):
    assert t["kind"]=="check" and t["stage"]==phase and t["order"]==shuffled(rng,len(MENU))
    assert set(t["passed"])==({"1"} if c.mode=="published" else {"1","16"})
    return all(z==[True]*len(MENU) for z in t["passed"].values())


def timing(t,c,rng):
    assert t["kind"]=="time" and t["wall_s"]>0
    assert len(t["order"])==len(t["elapsed_us"])==BLOCKS
    x={z:[] for z in MENU}
    for order,times in zip(t["order"],t["elapsed_us"],strict=True):
        assert order==shuffled(rng,len(MENU))
        for i,value in zip(order,times,strict=True):
            assert isfinite(value) and value>0
            x[MENU[i]].append(value/copies(c))
    assert all(len(q)==BLOCKS for q in x.values())
    return x,t["exact"]==[BLOCKS]*len(MENU)


def probes(rows,r):
    assert len(rows)==2
    observed=[]
    support=[]
    for t,cache in zip(rows,("bf16","fp8"),strict=True):
        assert t["kind"]=="probe" and t["cache"]==cache and t["passed"]==(not t["errors"])
        assert set(t["errors"])<=set(HISTORY)
        if t["passed"]:
            support.append(cache)
        for key in HISTORY:
            detail=t["errors"].get(key,{})
            observed.append(dict(run=r,cache=cache,arm=key,usable=int(t["passed"]),
                                 compiled=int(not detail),kind=detail.get("name"),message=detail.get("detail")))
    assert "bf16" in support
    return support,observed


def parse(folder,r,d2,preflight=False):
    raw=data(folder/f"history-{r}.jsonl.gz")
    env,config=raw[:2]
    sm=config["sm"]
    assert env["seed"]==seed(r) and config["kind"]=="configuration" and sm>0
    assert (config["run"],config["smoke"])==(r,preflight)
    assert not config["allow_tf32"] and tuple(config["arms"])==ARMS
    assert config["blocks"]==BLOCKS and tuple(map(tuple,config["menu"]))==MENU
    assert config["scheduler"]==METADATA and config["public"]==GIST and config["benchmark"]==GIST_DIGEST
    assert config["commits"]==audit(read(FILE))
    assert all(not t["other"] for t in flatten_hw(raw))
    support,eligibility=probes(raw[2:4],r)
    groups=by(raw[4:-1],("position",))
    rng=Random(seed(r))
    checks=[]
    times=[]
    manifest={}
    repeated={}
    for i,c in enumerate(schedule(r,support)):
        rows=groups.pop((i,))
        assert all(v["case"]==c.key and v["run"]==r for v in rows)
        b,z,pre,*rest,post,end=rows
        assert b["kind"]=="case" and z["kind"]=="capture"
        note,refs=arrays(b,c,sm,d2[0])
        manifest[c.key]=(note,refs)
        if c.mode=="published":
            key=c.batch,c.cache
            value={k:v for k,v in note.items() if k!="splits"},refs
            assert repeated.setdefault(key,value)==value
        record,ok=capture(z,c,sm,r,rng,d2[1],refs)
        ok=verify(pre,c,rng,"before") and ok
        x=None
        if ok and not preflight:
            event,=rest
            x,ok=timing(event,c,rng)
        else:
            assert not rest
        ok=verify(post,c,rng,"after") and ok
        assert end["kind"]=="case_end" and end["passed"]==ok and end["intact"]
        assert end["wall_s"]>0 and end["bytes"]>0
        checks.extend(dict(**v,valid=int(ok),seconds=end["wall_s"],memory=end["bytes"]) for v in record)
        if x:
            times.append((r,c,sm,x,int(ok)))
    assert not groups
    assert len(checks)==len(ARMS)*(31+8*LAYERS*len(support))
    return eligibility,checks,times,manifest
