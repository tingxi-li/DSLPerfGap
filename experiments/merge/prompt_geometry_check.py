"""Decode frozen prefill jobs, their actual launches and projection checks."""
from math import isfinite
from random import Random

from .graph_report import by
from .prompt_geometry_design import (ARMS,BLOCKS,CELLS,JOBS,LENGTHS,NEW,OLD,SCALE,SOURCE,
                                     WIDTHS,cases,label,plan,seed)
from .review_fix_check import valid_hash
from .stats import data,flatten_hw

ORIG="e1d016ccfb271e5f34b40f9bcdc639d10d96347b3809ae46f79d2158b25a4ac9"
HASHES=dict(new=ORIG,bb=ORIG,
            skip="ddc204f4376d1a7393d52a9fb23e55a20c921fc0b264088a77cfba5c5bff791d",
            key="521326897b8a016a5ff84bc2a8b01502e4cdf9cf440599ec62c3b599d121ee80",
            value="e7788e4e9ae957cc8ddb0a8f18386a122b2fcdc126439a95448d251bd096685f",
            both="cee8f70494884a1df4ac77bc339642a07306aac7fd57deb0fe0b1c3b24a52bba",
            bound="d580f9887e8c5b0f90fd6e9c20b5da8c4c9371caa29485429028b5dbad49c4ed")
TAGS=[label(*j) for j in JOBS]


def shuffled(values,rng):
    order=list(values)
    rng.shuffle(order)
    return order


def spec(v,arm,n,h,r):
    assert len(v)==1+int(arm in OLD)
    for z in v:
        assert valid_hash(z["cubin"]) and z["instructions"]>0 and z["stack"]>=0
        assert z["regs"]==z["registers"] and z["warps"]==4
        assert min(z[k] for k in ("shared","ldl","stl","spills"))>=0
    p=v[0]
    if arm in OLD:
        m=64 if arm in ("m64","m64u1") else 128
        u=1 if arm in ("u1","m64u1") else 4
        assert p["kernel"]=="_fwd_kernel" and p["grid"]==[1,h,n//m]
        assert (p["BLOCK_M"],p["BLOCK_N"],p["num_unroll_cache"])==(m,64,u)
        assert v[1]["kernel"]=="kernel_paged_attention_2d" and v[1]["grid"]==[1,h//r]
    else:
        assert p["kernel"]=="kernel_unified_attention_2d" and p["grid"]==[n//(16//r)+1,h//r]
        assert p["BLOCK_Q"]==16//r
    return {k:(" ".join(map(str,a)) if k=="grid" else a) for k,a in p.items()}


def capture(q,n,h,r,rng):
    assert [(u["d"],u["arm"]) for u in q]==shuffled(JOBS,rng)
    records={}
    meta={}
    for x in q:
        key=(x["d"],x["arm"])
        records[key]=x["meta"]
        meta[key]=spec(x["meta"],x["arm"],n,h,r)
    for d in WIDTHS:
        assert records[d,"old"]==records[d,"aa"] and records[d,"new"]==records[d,"bb"]
    return meta


def checks(q,direct):
    assert [(u["d"],u["arm"]) for u in q]==list(JOBS)
    out={}
    for u in q:
        assert u["stage"]==direct and valid_hash(u["projected"])
        good=u["copies"] and u["padding"] and u["finite"] and u["l2"]<=.002
        assert good==u["valid"]
        assert u["passed"]==(good and u["same"] and (u["arm"] not in ("aa","bb") or u["exact"]))
        if u["arm"] in ("old","new"):
            assert u["exact"] and u["same"]
        if u["d"]==64:
            assert u["narrow"] and u["padding"]
        out[u["d"],u["arm"]]={k:u[k] for k in ("passed","l2","exact","narrow","projected",
                                                "copies","padding","same","finite")}
    return out


def samples(t,rng,captured):
    assert t["phase"]=="whole" and t["inner"]==1 and t["prep"]=="evict"
    assert t["order"]==[shuffled(captured,rng) for _ in range(BLOCKS)]
    shuffled(captured,rng)  # warmup
    assert list(t["samples"])==captured
    rows={k:t["samples"][label(*k)] for k in JOBS}
    assert all(len(seq)==BLOCKS and all(isfinite(x) and x>0 for x in seq) for seq in rows.values())
    assert sum(map(sum,rows.values()))/1e6<=t["wall_s"]*1.001
    return rows


def parse(folder,r,preflight=False):
    z=data(folder/f"geometry-{r}.jsonl.gz")
    cfg=z[1]
    assert z[0]["seed"]==seed(r)
    assert cfg["kind"]=="configuration" and cfg["run"]==r and cfg["smoke"]==preflight
    assert tuple(cfg["arms"])==ARMS and cfg["blocks"]==BLOCKS and not cfg["tf32"]
    assert cfg["source"]==SOURCE and cfg["hashes"]==HASHES
    assert all(not v["other"] for v in flatten_hw(z))
    parts=by(z[2:-1],("position",))
    order=Random(seed(r))
    observations=[]
    validations=[]
    inputs={}
    for i,(n,h,s) in enumerate(cases(r)):
        q=parts.pop((i,))
        common=dict(run=r,case=CELLS.index((n,h,s)),length=n,heads=h,ratio=s,kv=h//s)
        assert all(all(t[k]==a for k,a in common.items()) for t in q)
        items=by(q,("kind",))
        inp,=items["input",]
        assert (inp["q"],inp["k"])==plan(h,s) and inp["scale"]==SCALE
        assert valid_hash(inp["reference"]) and len(inp["source"])==3
        assert all(valid_hash(t) for t in inp["source"])
        values=inp["source"],inp["reference"]
        assert inputs.setdefault(n,values)==values
        gathered=capture(items["launch",],n,h,s,order)
        captured=shuffled(TAGS,order)
        assert [x["arm"] for x in items["setup",]]==captured
        u=items["check",]
        start=checks(u[:len(JOBS)],"before")
        end=checks(u[len(JOBS):],"after")
        assert start==end
        ok=all(v["passed"] for v in start.values())
        tail,=items["end",]
        assert ok==tail["ok"] and tail["seconds"]>0 and tail["bytes"]>0
        for (d,a),t in start.items():
            numeric={k:int(v) if isinstance(v,bool) else v for k,v in t.items()}
            validations.append(dict(**common,d=d,arm=a,valid=int(ok),seconds=tail["seconds"],
                                    reference=inp["reference"],**numeric,**gathered[d,a]))
        if ok and not preflight:
            event,=items["time",]
            observations.append((common,samples(event,order,captured)))
        else:
            assert ("time",) not in items
    assert not parts and len(validations)==len(CELLS)*len(JOBS)==384
    return validations,observations,inputs
