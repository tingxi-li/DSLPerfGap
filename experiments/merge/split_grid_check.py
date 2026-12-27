"""Read D3 captures on CPU. Recover inputs, physical grids, binaries and paired blocks."""
from hashlib import sha256
import json
from math import isfinite,prod
from random import Random

import numpy as np

from .design import read
from .graph_report import by
from .review_fix_check import METADATA,shape,shuffled,valid_hash
from .review_fix_source import ROWS,validate
from .split_grid_design import (ARMS,BLOCKS,COPIES,RUNTIME,REPLACE,extent,plan,
                                schedule,seed,stride)
from .stats import data,flatten_hw

MODIFIED="f3c05442cd72da1c82488db134f55a977e4d7bbb4d24df7ba8a6a3b2b1c6a78b"


def sig(x):
    return sha256(x.astype("<i4").tobytes()).hexdigest()


def inputs(buf,g,sm,d2):
    desc=g.describe(sm)
    assert buf["spec"]==json.loads(json.dumps(desc))
    raw=buf["inputs"]
    assert len(raw)==len(g.members)
    if g.trio:
        for field in ("k","q","shape","stride","scale","v"):
            assert all(i["inputs"][field]==raw[0]["inputs"][field] for i in raw)
        assert all(v["common"]==raw[0]["active"] for v in raw)
    for c,t in zip(g.members,raw,strict=True):
        u=t["inputs"]
        n=c.length
        b=c.batch
        if g.trio:
            p=g.case.length+128
            assert t["pitch"]==p and valid_hash(t["active"])
            assert u["shape"]==[b*p,1,512] and u["stride"]==[576,576,1]
            assert u["scale"]==576**-.5 and u["v"]=="latent"
            assert all(valid_hash(u[k]) for k in ("q","k","reference"))
            assert u["splits"]==[c.requested(sm)]*b
            assert c.requested(sm)==c.live(sm) and plan(c,sm,"fixed")["per_split"]==256
            index=np.arange(b*p,dtype=np.int32).reshape(b,p)[:,:n].ravel()
            padded=np.pad(index,(0,b*(g.case.length+1-n)),constant_values=-1)
            assert sig(padded)==u["index"]
        else:
            assert t["pitch"]==c.length
            shape(c,sm,u)
            assert {k:v for k,v in u.items() if k!="splits"}==d2[c.key]
        assert sig(np.arange(b+1,dtype=np.int32)*n)==u["indptr"]


def launch(z,c,sm,arm):
    old=arm in ("base","aa")
    native="base" if old else "fixed"
    original=extent(c,sm,native)
    cfg=plan(c,sm,arm)
    assert z["plan"]==cfg
    i,j=z["first"],z["second"]
    assert i["original"]==[c.batch,c.tiles,original]
    assert i["original_stride"]==stride(c,sm,native)
    assert i["shape"]==[c.batch,c.tiles,cfg["width"]] and i["stride"]==cfg["stride"]
    assert j["shape"]==j["original"]==[c.batch,c.dimensions[0]]
    assert j["stride"]==j["original_stride"]==0
    assert len(z["trace"])==2
    for key,m in (("_fwd_grouped_kernel_stage1",i),("_fwd_kernel_stage2",j)):
        assert valid_hash(m["cubin"])
        assert m["regs"]>0 and m["spills"]>=0 and m["smem"]>=0
        t,=[v for v in z["trace"] if key in v["kernel"]]
        assert t["kind"]==t["status"]==0
        shape=m["shape"]+([1] if len(m["shape"])==2 else [])
        assert t["grid"]==shape and t["shared"]==m["smem"]
        assert prod(t["block"])==32*m["warps"]
    return dict(**cfg,first=i["cubin"],second=j["cubin"],
                registers=i["regs"],shared=i["smem"],spills=i["spills"],warps=i["warps"])


def common(z,c,sm):
    """Identities required before referring to a fixed binary or fixed grid."""
    assert set(z)==set(ARMS)
    same=lambda arms,key:len({z[a][key]["cubin"] for a in arms})==1
    assert same(("base","aa"),"first") and same(("base","aa"),"second")
    assert same(ARMS[2:],"second") and same(RUNTIME,"first")
    assert same(("flat","flat_live"),"first")
    assert same(("loop_live","loop_cap"),"first")
    native=stride(c,sm,"fixed")
    arm="loop"+str(native) if native else "flat"
    if arm in z:
        assert same((arm,"fixed","bb"),"first")
    for a,b in (("base","aa"),("fixed","bb")):
        assert z[a]["intermediate"]==z[b]["intermediate"] and z[a]["output"]==z[b]["output"]


def capture(batch,g,sm,r,d2):
    cols=batch["arms"]
    assert len(cols)==len(g.jobs)
    rows=[]
    good=True
    for i,(slot,a) in enumerate(g.jobs):
        q=cols[i]
        assert (q["position"],q["slot"],q["arm"])==(i,slot,a)
        c=g.members[slot]
        meta=launch(q,c,sm,a)
        records={k:cols[g.jobs.index((slot,k))] for k in ARMS}
        if a=="base":
            common(records,c,sm)
        h=records["base"]
        f=records["fixed"]
        assert len(q["intermediate"])==2 and valid_hash(q["output"])
        assert all(valid_hash(t) for t in q["intermediate"])
        assert q["same"]==(q["intermediate"]==f["intermediate"])
        assert q["same_old"]==(q["intermediate"]==h["intermediate"])
        if not g.trio and a in ("base","fixed"):
            past=d2[c.key,a]
            assert q["output"]==past["output"] and q["intermediate"]==past["intermediate"]
        for key in ("reference","old","final"):
            z=q[key]
            total=c.batch*c.dimensions[0]*c.dimensions[-1]
            assert 0<=z["bad"]<=z["changed"]<=total
            if z["finite"]:
                assert (z["changed"]==0)==(z["max_abs"]==0)
                assert all(isfinite(z[k]) and z[k]>=0 for k in ("max_abs","l2"))
            else:
                assert z["bad"]==total
        ok=not (q["reference"]["bad"] or q["old"]["bad"])
        if a in ("base","aa"):
            ok=ok and q["same_old"] and not q["old"]["changed"]
        else:
            ok=ok and q["same"] and not q["final"]["changed"]
        good=ok and good
        rows.append(dict(case=g.key,slot=slot,arm=a,run=r,trio=int(g.trio),batch=c.batch,
                         length=c.length,mode=c.mode,mla=int(c.mla),sm=sm,**meta,output=q["output"],
                         partial_output=q["intermediate"][0],partial_lse=q["intermediate"][1],
                         same=int(q["same"]),same_old=int(q["same_old"]),
                         old_changed=q["old"]["changed"],final_changed=q["final"]["changed"],
                         reference_bad=q["reference"]["bad"],reference_max=q["reference"]["max_abs"],
                         reference_l2=q["reference"]["l2"],numeric=int(ok)))
    for a in ARMS:
        assert len({t["first"] for t in rows if t["arm"]==a})==1
        assert len({t["second"] for t in rows if t["arm"]==a})==1
    return rows,good


def timing(event,g,rng):
    assert event["kind"]=="time" and event["wall_s"]>0
    assert len(event["elapsed_us"])==len(event["order"])==BLOCKS
    batches={key:[] for key in g.jobs}
    for seq,vals in zip(event["order"],event["elapsed_us"],strict=True):
        assert seq==shuffled(rng,len(g.jobs))
        for pos,us in zip(seq,vals,strict=True):
            assert isfinite(us) and us>0
            batches[g.jobs[pos]].append(us/COPIES)
    assert all(len(v)==BLOCKS for v in batches.values())
    return batches,event["exact"]==[BLOCKS]*len(g.jobs)


def check(batch,g,rng,stage):
    assert batch["stage"]==stage and batch["kind"]=="check"
    assert batch["order"]==shuffled(rng,len(g.jobs))
    assert set(batch["passed"])=={"1",str(COPIES)}
    return all(v==[True]*len(g.jobs) for v in batch["passed"].values())


def history(path):
    from .review_fix_check import parse
    _,_,u=parse(path,0)
    past={}
    for v in data(path/"review-0.jsonl.gz"):
        if v["kind"]=="capture":
            for a in ("base","fixed"):
                past[v["case"],a]=v["results"][a]
    assert len(past)==62 and len(u)==31
    return u,past


def parse(folder,r,d2,preflight=False):
    raw=data(folder/f"grid-{r}.jsonl.gz")
    env,config=raw[:2]
    sm=config["sm"]
    assert sm>0 and env["seed"]==seed(r) and config["kind"]=="configuration"
    assert (config["run"],config["smoke"])==(r,preflight)
    assert not config["allow_tf32"] and tuple(config["arms"])==ARMS
    assert config["blocks"]==BLOCKS and config["copies"]==COPIES
    assert config["scheduler"]==METADATA and tuple(config["substitution"])==REPLACE
    assert config["modified"]==MODIFIED and config["commits"]==read(ROWS)
    validate(config["commits"])
    assert all(not v["other"] for v in flatten_hw(raw))
    batches=by(raw[2:-1],("position",))
    rng=Random(seed(r))
    checks=[]
    signals=[]
    for i,g in enumerate(schedule(r)):
        batch=batches.pop((i,))
        assert all(t["run"]==r and t["case"]==g.key for t in batch)
        buf,arms,pre,*rest,post,end=batch
        assert buf["kind"]=="case" and arms["kind"]=="capture"
        inputs(buf,g,sm,d2[0])
        assert arms["order"]==shuffled(rng,len(g.jobs))
        rows,ok=capture(arms,g,sm,r,d2[1])
        ok=check(pre,g,rng,"before") and ok
        block=None
        if not preflight and ok:
            event,=rest
            block,ok=timing(event,g,rng)
        else:
            assert not rest
        ok=check(post,g,rng,"after") and ok
        assert end["kind"]=="case_end" and end["passed"]==ok and end["intact"]
        assert end["bytes"]>0 and end["wall_s"]>0
        checks.extend(dict(**t,valid=int(ok),seconds=end["wall_s"]) for t in rows)
        if block is not None:
            signals.append((r,g,block,int(ok),sm))
    assert not batches and len(checks)==825
    return checks,signals
