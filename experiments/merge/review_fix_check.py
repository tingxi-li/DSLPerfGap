"""D2. Reconstruct warm schedules and launch geometry without GPU dependencies."""
from math import isfinite,prod
from random import Random
from statistics import median
import re

from .build import HERE
from .design import read
from .graph_report import by
from .review_fix_source import ROWS,validate
from .review_fix_design import (ARMS,BLOCKS,COPIES,MAX_LENGTH,MENU,PHASES,
                                schedule,seed)
from .stats import data,flatten_hw,pair

METADATA="947bd8494859eb9b98e939dbf907041784c0730af8f59720b997608d5222ab55"
PAIRS=(("aa","base","aa"),("draft","base","draft"),("draft_copy","aa","draft"),
       ("grid","draft","grid"),("merge","grid","fixed"),("fixed","base","fixed"),
       ("fixed_copy","aa","fixed"),("joint","draft","fixed"))


def shuffled(rng,n):
    p=list(range(n))
    rng.shuffle(p)
    return p


def valid_hash(value):
    return bool(re.fullmatch("[0-9a-f]{64}",value))


def shape(c,sm,x):
    b,n=c.batch,c.length
    h,k,d,v=c.dimensions
    assert x["splits"]==[c.requested(sm)]*b
    assert x["shape"]==[b*n,k,v]
    assert x["stride"]==[k*d,d,1]
    assert c.mla==(x["v"]=="latent")
    assert c.mla or valid_hash(x["v"])
    assert x["scale"]==d**-.5
    assert all(valid_hash(x[z]) for z in ("q","k","indptr","index","reference"))
    assert 0<c.live(sm)<=c.requested(sm)<=c.cap(sm)


def plans(c,sm,traces):
    assert set(traces)==set(ARMS) and traces["aa"]==traces["base"]
    for a,t in traces.items():
        assert set(t)==set(PHASES)
        assert len(t["stage1"])==len(t["stage2"])==1
        i,j=t["stage1"][0],t["stage2"][0]
        assert len(t["both"])==2 and all(z in t["both"] for z in (i,j))
        assert i["grid"]==[c.batch,c.tiles,c.extent(sm,a)] and "_fwd_grouped_kernel_stage1" in i["kernel"]
        assert j["grid"]==[c.batch,c.dimensions[0],1] and "_fwd_kernel_stage2" in j["kernel"]
        for cell in (i,j):
            assert cell["kind"]==cell["status"]==0
            assert len(cell["block"])==3 and 32<=prod(cell["block"])<=1024
            assert prod(cell["block"])%32==0 and 0<=cell["shared"]<=250000
        expected=c.live(sm)
        yield dict(arm=a,grid=c.extent(sm,a),cap=c.cap(sm),requested=c.requested(sm),live=expected,
                   programs=prod(i["grid"]),with_work=min(expected,c.extent(sm,a))*c.tiles*c.batch,
                   blocks2=prod(j["grid"]),threads1=prod(i["block"]),threads2=prod(j["block"]),
                   smem1=i["shared"],smem2=j["shared"])


def correctness(rows,c,sm,preflight,rng):
    begin,capture,check,*rest=rows
    assert [v["kind"]for v in (begin,capture,check)]==["case","capture","check"]
    assert begin["spec"]==c.description(sm)
    shape(c,sm,begin["inputs"])
    assert capture["order"]==shuffled(rng,len(ARMS))
    plan=list(plans(c,sm,capture["trace"]))
    values=capture["results"]
    assert set(values)==set(ARMS) and values["base"]==values["aa"]
    total=prod((c.batch,c.dimensions[0],c.dimensions[-1]))
    ok=True
    record={}
    for arm,p in values.items():
        assert valid_hash(p["output"]) and len(p["intermediate"])==2 and all(map(valid_hash,p["intermediate"]))
        for label in ("reference","old","draft"):
            r=p[label]
            assert 0<=r["bad"]<=r["changed"]<=total
            if r["finite"]:
                assert all(isfinite(r[z]) and r[z]>=0 for z in ("max_abs","l2"))
                assert (r["changed"]==0)==(r["max_abs"]==0)
            else:
                assert r["bad"]==total and r["max_abs"] is None
            if label in ("reference","old"):
                ok=ok and r["finite"] and r["bad"]==0
        for name,target in (("old","base"),("draft","draft")):
            if p["output"]==values[target]["output"]:
                assert p[name]["changed"]==0
        record[arm]=dict(output=p["output"],values=total,reference_bad=p["reference"]["bad"],
                         reference_max=p["reference"]["max_abs"],reference_l2=p["reference"]["l2"],
                         changed=p["old"]["changed"],draft_changed=p["draft"]["changed"],
                         old_max=p["old"]["max_abs"],old_l2=p["old"]["l2"],
                         old_partials=int(p["intermediate"]==values["base"]["intermediate"]),
                         draft_partials=int(p["intermediate"]==values["draft"]["intermediate"]))
    def check_result(row,stage):
        assert row["kind"]=="check" and row["stage"]==stage
        assert row["order"]==shuffled(rng,len(MENU))
        assert set(row["passed"])=={"1",str(COPIES)}
        return all(items==[True]*len(MENU) for items in row["passed"].values())
    ok=check_result(check,"before") and ok
    if preflight or not ok:
        assert len(rest)==2
        event=None
    else:
        event=rest.pop(0)
        assert event["kind"]=="time"
        event["reconstructed"]=unpack(event,rng)
        ok=event["exact"]==[BLOCKS]*len(MENU)
    post,end=rest
    ok=check_result(post,"after") and ok
    assert end["kind"]=="case_end" and end["passed"]==ok and end["intact"]
    assert end["bytes"]>0 and end["wall_s"]>0
    checks=[dict(**r,**record[r["arm"]],valid=int(ok),seconds=end["wall_s"]) for r in plan]
    return checks,event,ok


def unpack(t,rng):
    assert t["wall_s"]>0 and len(t["exact"])==len(MENU)
    assert len(t["order"])==len(t["elapsed_us"])==BLOCKS
    values={arm:[] for arm in MENU}
    for keys,block in zip(t["order"],t["elapsed_us"],strict=True):
        assert keys==shuffled(rng,len(MENU))
        for i,raw in zip(keys,block,strict=True):
            assert isfinite(raw) and raw>0
            values[MENU[i]].append(raw/COPIES)
    return values


def measures(samples):
    for phase in PHASES:
        for word,base,changed in PAIRS:
            x=samples[phase,base]
            y=samples[phase,changed]
            yield dict(phase=phase,contrast=word,old=base,new=changed,**pair(x,y))


def parse(folder,r,preflight=False):
    raw=data(folder/f"review-{r}.jsonl.gz")
    env,config=raw[:2]
    sm=config["sm"]
    assert sm>0 and env["seed"]==seed(r) and config["kind"]=="configuration"
    assert (config["run"],config["smoke"])==(r,preflight)
    assert not config["allow_tf32"] and config["max_length"]==MAX_LENGTH
    assert config["blocks"]==BLOCKS and config["copies"]==COPIES
    assert config["scheduler"]==METADATA and tuple(map(tuple,config["menu"]))==MENU
    assert config["commits"]==read(ROWS)
    validate(config["commits"])
    assert all(not v["other"] for v in flatten_hw(raw))
    batches=by(raw[2:-1],("position",))
    rng=Random(seed(r))
    checks=[]
    timings=[]
    inputs={}
    for i,c in enumerate(schedule(r)):
        rows=batches.pop((i,))
        assert all(b["run"]==r and b["case"]==c.key for b in rows)
        group,event,ok=correctness(rows,c,sm,preflight,rng)
        fields=dict(run=r,case=c.key,mode=c.mode,mla=int(c.mla),batch=c.batch,length=c.length,sm=sm)
        checks.extend(dict(**fields,**t) for t in group)
        metadata=rows[0]["inputs"]
        inputs[c.key]={k:v for k,v in metadata.items() if k!="splits"}
        if ok and not preflight:
            timings.extend(dict(**fields,**v) for v in measures(event["reconstructed"]))
    for c in schedule(r):
        if c.mode=="normal":
            assert inputs[c.key]==inputs[c.key.replace("normal","deterministic")]
    assert not batches
    return checks,timings,inputs
