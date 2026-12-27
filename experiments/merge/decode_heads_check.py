"""Reconstruct geometries, controls, layouts and raw timings without CUDA."""
from collections import Counter
from math import isfinite

from .backend_check import accuracy,decode,hexdigest
from .backend_design import documents
from .backend_source import records
from .decode_heads_design import (ARMS,BLOCKS,COPIES,DUP,MENU,MODEL,SHAPES,schedule,seed)
from .graph_report import by
from .stats import data,flatten_hw


def launches(t):
    assert t["copies"]==[1,COPIES] and t["pointer_groups"]==1 and t["bytes"]>0
    assert set(t["shapes"])==set(t["plans"])==set(SHAPES)
    for code,c in SHAPES.items():
        c.verify()
        assert t["shapes"][code]==dict(**c.coordinates(),pitches=c.pitches(),split=64,block=16)
        plans=t["plans"][code]
        assert set(plans)==set(ARMS)
        assert all(plans[a]==plans[b] for a,b in DUP.items())
        for arm,(g,r) in ARMS.items():
            p=plans[arm]
            assert p["nodes"]==2 and decode(p)==Counter({
                ("paged",c.k,g,1,0):1,("reduce",1,c.h,1,0):1})
            info={}
            for s in p["launch"]:
                op,x,y,z,w,m=s.split("/")
                assert w=="128"
                info[op+"_smem"]=int(m)
            yield dict(**c.coordinates(),arm=arm,g=g,r=r,programs=g*c.k,
                       **{k+"_pitch":" ".join(map(str,v)) for k,v in c.pitches().items()},**info)


def timing(t):
    assert t["kind"]=="time" and len(t["order"])==BLOCKS
    indices=list(range(len(MENU)))
    assert all(sorted(o)==indices for o in t["order"])
    v=t["samples"]
    assert len(v)==len(t["exact"])==len(indices)
    assert all(type(k)==int and 0<=k<=BLOCKS for k in t["exact"])
    assert all(len(z)==BLOCKS and all(isfinite(x) and x>0 for x in z) for z in v)
    assert sum(map(sum,v))/1e6<t["wall_s"]*1.001
    return {pair:[u/COPIES for u in z] for pair,z in zip(MENU,v,strict=True)}


def guards(t):
    assert set(t["checks"])==set(str(i) for i in range(len(MENU)))
    result=[]
    for i in range(len(MENU)):
        c=t["checks"][str(i)]
        assert set(c)=={"exact","integrity"} and all(type(x)==bool for x in c.values())
        result.append(c["exact"] and c["integrity"])
    return result


def verify(batch,common,smoke):
    x,l,h,z=batch[0],batch[1],batch[-2],batch[-1]
    assert [v["kind"] for v in batch]==["request","validation"]+([] if smoke else ["time"])+["validation","finish"]
    assert z["intact"] and l["stage"]=="before" and h["stage"]=="after"
    before=guards(l)
    after=guards(h)
    clocks=[None]*len(MENU) if smoke else batch[2]["exact"]
    recorded=z["decisions"]
    assert set(recorded)==set(str(i) for i in range(len(MENU)))
    probes=x["probes"]
    assert set(probes)==set(SHAPES)
    index={pair:i for i,pair in enumerate(MENU)}
    for code,c in SHAPES.items():
        item=probes[code]
        for name in ("history","stock"):
            accuracy(item[name],"local")
        valid=all(item[w] for w in ("guard","padded","copies"))
        valid&=item["history"]["valid"] and item["stock"]["valid"] and (c.h!=14 or item["history"]["exact"])
        assert hexdigest(item["projected"]) and hexdigest(item["output"]) and item["valid"]==valid
        assert item["projected"]!=x["source"] or item["history"]["exact"]
        other=("fixed" if c.layout=="compact" else "compact")+code[code.index("-"):]
        matched=item["output"]==probes[other]["output"]
        live=[]
        past=[]
        future=[]
        timed=[]
        for arm in ARMS:
            i=index[code,arm]
            passed=valid and matched and before[i] and after[i] and (smoke or clocks[i]==BLOCKS)
            assert passed==recorded[str(i)]
            live.append(passed)
            past.append(before[i])
            future.append(after[i])
            timed.append(clocks[i])
        yield dict(**common,**c.coordinates(),projected=item["projected"],output=item["output"],
                   projected_exact=int(item["history"]["exact"]),stock_exact=int(item["stock"]["exact"]),
                   parent_l2=item["history"]["relative"],reference_l2=item["stock"]["relative"],
                   duplicates=int(item["copies"]),guard=int(item["guard"]),padding=int(item["padded"]),
                   same_layout_result=int(matched),arms=len(ARMS),before=sum(past),after=sum(future),
                   timed=None if smoke else sum(timed),valid=int(all(live)))


def parse(folder,r,smoke=False):
    raw=data(folder/f"{MODEL}-{r}.jsonl.gz")
    e,cfg=raw[:2]
    assert cfg["kind"]=="configuration" and cfg["source"]==records() and cfg["run"]==r
    assert e["seed"]==seed(r) and cfg["blocks"]==BLOCKS and cfg["smoke"]==smoke
    assert cfg["copies"]==COPIES and tuple(map(tuple,cfg["menu"]))==MENU
    assert all(s["other"]==0 for s in flatten_hw(raw))
    cases=by(raw[2:-1],("position",))
    groups=schedule(r,smoke)
    assert len(cases)==len(groups)
    docs={int(t["request"]):t for t in documents() if int(t["run"])==r}
    frames=[]
    checks=[]
    events=[]
    for position,(q,ids) in enumerate(groups):
        section=cases[position,]
        begin,frame,end=section[0],section[1],section[-1]
        assert all(t["n"]==q["n"] and t["run"]==r for t in section)
        assert (begin["kind"],frame["kind"],end["kind"])==("case","capture","case_end")
        assert begin["params"]==q and begin["order"]==ids and end["wall_s"]>0 and end["peak"]>=frame["bytes"]
        info=dict(run=r,n=q["n"],index=q["index"],position=position)
        frames.extend(dict(**info,**z) for z in launches(frame))
        tables=by(section[2:-1],("request",))
        assert [z for z, in tables]==ids
        for j in ids:
            batch=tables[j,]
            x=batch[0]
            assert x["doc"]==docs[j]["doc"] and x["document"]==docs[j][MODEL]
            common=dict(**info,request=j,doc=x["doc"])
            for name in ("token_digest","inputs","history","page_digest","reference","source"):
                assert hexdigest(x[name])
                common[name]=x[name]
            flags=list(verify(batch,common,smoke))
            checks.extend(flags)
            if not smoke:
                events.append(dict(**info,request=j,doc=x["doc"],samples=timing(batch[2]),
                                   valid={t["code"]:t["valid"] for t in flags}))
    return frames,checks,events


def match(checks,prior):
    ref={(int(p["n"]),int(p["run"]),int(p["request"])):p for p in prior
         if p["model"]==MODEL and p["arm"]=="new"}
    for h in checks:
        row=ref[h["n"],h["run"],h["request"]]
        assert all(h[k]==row[k] for k in ("doc","token_digest","inputs","history","page_digest","reference"))
        assert h["source"]==row["output"]
        h["anchor_valid"]=int(row["valid"])
        h["matched"]=1
