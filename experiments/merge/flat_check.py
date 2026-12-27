"""K2b. Reconstruct actual layouts, graph selections, numeric matches and schedules."""
from collections import Counter
from math import isfinite,prod
import json

import numpy as np

from experiments.pilot.vision_assets import CORPUS_HASH
from .aten_frame import digest
from .build import HERE
from .flat_assets import BATCHES,MODELS,PIXELS,REPS,indices,resources
from .flat_design import (CHANGE,COMMON,COPY,DTYPES,FULL_BLOCKS,HOST_BLOCKS,LOCAL_BLOCKS,
                          SITE,TOL,all_sites,arms,assignment,eager,exposed,info,layouts,
                          order,paths,requests,seed,signature,take_flat,validate_sequence)
from .graph_report import by
from .stats import data,pair

KEYS=("model","dtype","batch","layout")
LOCAL=("single","steady")
DRIVER=("full","host")


def placement(q,name,plan,meta):
    study=info(q)
    decl=all_sites(q)
    touched=int(study["exposed"])*2
    n=int(study["arrays"])
    counts=dict(native=0,packed=n,restored=n-touched,isolated=touched)
    assert meta["count"]==n and meta["vector"]==int(study["parameters"])
    assert meta["affected"]==touched and meta["packed"]==counts[name]
    assert meta["layout"]==name and meta["address_match"] and len(meta["digest"])==64
    if name=="native":
        assert meta["digest"]==digest(json.dumps([]))
    sites=plan["sites"]
    actual=[x["name"] for x in sites]
    slots={}
    for i,x in enumerate(sites):
        source=decl[x["name"]]
        assert x["ordinal"]==i and x["shape"][-1]==int(source["width"]) and x["eps"]==float(source["eps"])
        assert x["xmod"]==0 and len(x["stride"])==len(x["shape"])
        for col,k in (("gamma","wmod"),("beta","bmod")):
            assert x[k]==(int(source[col])%4 if take_flat(name,int(source["exposed"])) else 0)
        assert bool(x["wmod"] or x["bmod"])==exposed(q,x["name"],name)
        assert x["slot"]==slots.setdefault(signature(x),len(slots))
    assert set(plan["alternatives"])==set(arms(q,name))
    for a,v in plan["alternatives"].items():
        choices=assignment(q,actual,name,a)
        assert v==[j for j,z in enumerate(actual) if choices[z]=="new"]
    return sites


def quality(z,b=0):
    assert min(z["max_abs"],z["relative"])>=0 and all(isfinite(z[k]) for k in ("max_abs","relative"))
    assert bool(z["exact"])==(z["max_abs"]==0)
    if z["exact"]:
        assert z["strict"]
    if z["strict"]:
        assert z["accepted"]
    if b:
        assert 0<=z["prediction"]<=b and (not z["exact"] or z["prediction"]==b)
    else:
        assert z["prediction"] is None


def validate(t,names,copies=1):
    phase=t["phase"]
    blocks,prep=dict(single=(LOCAL_BLOCKS,"evict"),steady=(LOCAL_BLOCKS,None),
                     full=(FULL_BLOCKS,None),host=(HOST_BLOCKS,"sync"))[phase]
    assert t["inner"]==1 and t["prep"]==prep and t["wall_s"]>0
    assert t.get("copies",1)==copies
    assert len(t["order"])==blocks and all(sorted(u)==sorted(names) for u in t["order"])
    assert set(t["samples"])==set(names)
    assert all(len(z)==blocks for z in t["samples"].values())
    return {a:np.asarray(x)/copies for a,x in t["samples"].items()}


def local(group,tag,sites,smoke):
    initial,final=group[0],group[-1]
    assert initial["kind"]=="site" and final["kind"]=="site_end"
    j=initial["slot"]
    members=[q for q in sites if q["slot"]==j]
    first=members[0]
    assert first["name"]==initial["name"] and len(initial["activation"])==64
    key,layout=tag["model"],tag["layout"]
    path=paths(key,first["name"],layout)
    assert final["intact"] and final["elapsed"]>0
    assert set(initial["checks"])==set(SITE) and initial["checks"]["old"]==initial["checks"]["aa"]
    tests=[initial["changed"],*initial["checks"].values()]
    for v in tests:
        quality(v)
    info=dict(**tag,slot=j,name=first["name"],first=first["ordinal"],frequency=len(members),
              shape=json.dumps(first["shape"]),stride=json.dumps(first["stride"]),eps=first["eps"],
              contiguous=int(first["contiguous"]),wmod=first["wmod"],bmod=first["bmod"],path=path,
              size=prod(first["shape"]),activation=initial["activation"],seconds=final["elapsed"],
              valid=int(all(z["accepted"] for z in tests)),strict=int(all(z["strict"] for z in tests)),
              exact=int(initial["changed"]["exact"]),abs_max=max(z["max_abs"] for z in tests))
    measurements=[]
    phases=by(group[1:-1],("phase",))
    assert set(phases)=={(p,) for p in LOCAL}
    for (phase,),qs in phases.items():
        end=qs[-1]
        assert end["kind"]=="capture" and len(qs)==(1 if smoke else 2)
        copies=1 if phase=="single" else COPY
        assert end["copies"]==copies
        nodes=end["nodes"]
        assert nodes["old"]==nodes["aa"]
        assert all(set(end[k])==set(SITE) and all(end[k].values()) for k in ("before","after"))
        for a in SITE:
            row=nodes[a]
            two=a=="new" and path=="two"
            assert row["vector"]==copies*(not two)
            assert row["moments"]==row["affine"]==copies*two
            assert row["missing"]==0 and row["nodes"]==nodes["old"]["nodes"]+copies*two
            assert row["other"]==nodes["old"]["other"]
        if not smoke:
            t=qs[0]
            assert t["kind"]=="time"
            samples=validate(t,SITE,copies)
            aa=pair(samples["old"],samples["aa"])
            measurements.append(dict(**tag,slot=j,phase=phase,aa=aa["ratio"],aa_delta=aa["delta"],
                                     **pair(samples["old"],samples["new"]),
                                     ratios=samples["new"]/samples["old"]))
    return info,measurements


def request(group,tag,smoke):
    key,r,b,layout=(tag[x] for x in ("model","run","batch","layout"))
    labels=arms(key,layout)
    first,end=group[0],group[-1]
    assert first["kind"]=="output" and end["kind"]=="check" and end["intact"]
    i=first["request"]
    assert first["ids"]==indices(r,b)[i] and len(first["sha"])==64
    assert all(set(z)==set(labels) and all(z.values()) for z in (first["before"],end["after"]))
    quality(first["native"],b)
    if layout=="native":
        assert first["native"]["exact"]
    assert first["stock"]["stock"]["exact"] and first["old"]["old"]["exact"] and first["old"]["aa"]["exact"]
    checks=[]
    for a in labels:
        old,same=first["old"][a],first["stock"][a]
        quality(old,b)
        quality(same,b)
        h=first["output"][a]
        assert len(h)==64 and (h!=first["output"]["old"] or old["exact"])
        assert a!="aa" or h==first["output"]["old"]
        checks.append(dict(**tag,request=i,arm=a,ids=json.dumps(first["ids"]),input=first["sha"],output=h,
                           valid=int(old["accepted"] and same["accepted"]),
                           strict=int(old["strict"] and same["strict"]),
                           exact=int(old["exact"]),stock_exact=int(same["exact"]),
                           old_max=old["max_abs"],stock_max=same["max_abs"],l2=old["relative"],
                           argmax=old["prediction"],stock_argmax=same["prediction"],
                           native=int(first["native"]["accepted"]),native_exact=int(first["native"]["exact"]),
                           native_max=first["native"]["max_abs"],native_argmax=first["native"]["prediction"]))
    assert end["valid"]==all(z["valid"] for z in checks)
    timed=group[1:-1]
    expected=["full","host"] if eager(tag["dtype"],layout) else ["full"]
    assert sorted(x["phase"] for x in timed)==([] if smoke else expected)
    rows=[]
    for t in timed:
        assert t["kind"]=="time"
        phase=t["phase"]
        samples=validate(t,labels if phase=="full" else COMMON)
        aa=pair(samples["old"],samples["aa"])
        compare=[("old",a) for a in samples if a!="old"]+[("stock","old"),("stock","new")]
        for base,arm in compare:
            rows.append(dict(**tag,request=i,phase=phase,base=base,arm=arm,aa=aa["ratio"],aa_delta=aa["delta"],
                             **pair(samples[base],samples[arm])))
    return checks,rows


def parse(path,key,r,builds,smoke=False):
    raw=data(path)
    assert raw[0]["seed"]==seed(key,r)
    cfg,last=raw[1],raw[-2]
    pins=dict(line.split("==") for line in (HERE/"environment.txt").read_text().splitlines())
    assert cfg["kind"]=="configuration" and cfg["definition"]==info(key)
    assert cfg["corpus"]==CORPUS_HASH and cfg["resources"]==resources(key)
    assert cfg["tolerance"]=={k:list(v) for k,v in TOL.items()}
    assert cfg["preprocess"]["input_size"]==[3,PIXELS[key],PIXELS[key]]
    assert all(pins[k]==v for k,v in cfg["packages"].items())
    assert (cfg["model"],cfg["run"],cfg["smoke"])==(key,r,smoke)
    assert cfg["builds"]==builds
    expect=order(key,r)
    assert last["kind"]=="complete" and last["cases"]==len(expect)
    trials=by(raw[2:-2],("position",))
    assert list(trials)==[(n,) for n in range(len(expect))]
    count=0
    plan,sites_out,sites_time,checks,timings=[],[],[],[],[]
    for pos,(dtype,b,layout) in enumerate(expect):
        group=trials[(pos,)]
        start,end=group[0],group[-1]
        tag=dict(model=key,dtype=dtype,batch=b,layout=layout,run=r)
        assert all(z[k]==v for z in group for k,v in tag.items())
        assert start["kind"]=="case" and end["kind"]=="end" and end["intact"]
        sites=placement(key,layout,start["plan"],start["meta"])
        slots=sorted({z["slot"] for z in sites})
        chosen=[0] if smoke else requests(key,r,pos)
        assert start["requests"]==chosen
        block=next(j for j,z in enumerate(group) if z["kind"]=="setup")
        capture=group[block]
        assert set(capture["nodes"])==set(arms(key,layout))
        verify=validate_sequence(start["plan"],key,layout,capture["nodes"])
        assert verify==capture["impact"]
        for a,t in verify.items():
            when=start["plan"]["alternatives"][a]
            cmd=capture["nodes"][a]
            plan.append(dict(**tag,arm=a,sites=len(sites),slots=len(slots),affected=t["affected"],
                             used=len(when),locations=json.dumps(when),sequence=json.dumps([z["slot"] for z in sites]),
                             rest_identical=int(t["rest_identical"]),addresses=start["meta"]["digest"],
                             packed=start["meta"]["packed"],**cmd))
        queries=by(group[1:block],("slot",))
        assert sorted(queries)==[(j,) for j in slots]
        for j in slots:
            item,values=local(queries[(j,)],tag,sites,smoke)
            sites_out.append(item)
            sites_time.extend(values)
        results=by(group[block+1:-1],("request",))
        assert list(results)==[(j,) for j in chosen]
        failures=[]
        for j in chosen:
            score,pairs=request(results[(j,)],tag,smoke)
            checks.extend(score)
            timings.extend(pairs)
            if not all(x["valid"] for x in score):
                failures.append(j)
        assert failures==end["failures"]
        count+=len(failures)
    assert last["failures"]==count
    for rows,labels,columns in [
        (checks,("dtype","batch","request"),("input","ids")),
        (plan,("layout",),("addresses",)),
        (plan,("dtype","batch","layout"),("sequence",)),
    ]:
        for values in by(rows,labels).values():
            assert all(len({x[k] for x in values})==1 for k in columns)
    return plan,sites_out,sites_time,checks,timings
