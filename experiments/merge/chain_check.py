"""Q. Match each condition to its original K/L/M session and verify timing blocks."""
from collections import Counter
import json

import numpy as np

from . import aten_check as a,lanes_check as l,lm_check as m
from .build import RESULTS
from .chain_design import ARMS,BLOCKS,DESIGNS,PHASES,length,seed,sequence,workload
from .graph_report import by
from .stats import bound,data,pair

RECORDS=391
FAMILY=RECORDS*len(PHASES)*2


def manifest(root):
    return dict(aten=a.manifest(root),lanes=l.manifest(root),lm=m.manifest())


def source(raw,records,source,p,r):
    assert raw[0]["seed"]==DESIGNS[source].seed(p,r)
    assert raw[1]["builds"]==records and not raw[1]["smoke"]
    assert raw[1]["run"]==r and raw[1]["pr"]==p
    parts=by(raw[2:-2],("index",))
    output={}
    for i in range(17):
        rows=parts[i,]
        assert rows[0]["kind"]=="case" and rows[-1]["kind"]=="finish"
        setup=[z for z in rows if z["kind"]=="setup"]
        timed=[z for z in rows if z["kind"]=="time" and z["phase"]=="graph"]
        original=timed[0] if timed and rows[-1]["valid"] else None
        output[p,i]=(rows[0],setup[0] if setup else None,original)
    return output


def matches(study,q,part,case,meta):
    orig,new=part[0],part[1]
    assert orig["draw"]==case["draw"] and orig["q"]==case["params"]==q
    extra=orig["payload"]
    assert set(extra)==set(dict(aten=["layout","hashes"],lanes=["inplace","layout","meta"],lm=["meta"])[study])
    assert all(case[k]==v for k,v in extra.items()),(study,q["pr"],q["index"],"inputs")
    assert new["children"]==[1,16] and new["edges"]==[0,15]
    assert new["nodes"]["old"]==new["nodes"]["aa"]
    assert set(new["nodes"])==set(ARMS)
    if meta:
        for arm in ARMS:
            def signature(z):
                return Counter(json.dumps(v,sort_keys=True) for v in z["nodes"][arm])
            assert signature(new)==signature(meta),(study,q["pr"],q["index"],arm)
    identify={"aten":a.identify,"lanes":l.identify,"lm":m.identify}[study]
    for k in ("old","new"):
        identify(q,k,new["nodes"][k])


def quality(study,q,v):
    assert set(v["checks"])=={"1","16"}
    for key,t in v["checks"].items():
        assert set(t)==set(ARMS)
        valid=all(z["valid"] for z in t.values())
        if study=="lm":
            m.check_receipts(q,{},dict(results=t,valid=valid,intact=True,stage=key),[])
        elif study=="aten":
            for g in t.values():
                assert g["valid"]==all(y["valid"] for y in g["receipts"])
            checks={k:val["receipts"] for k,val in t.items()}
            a.reference(q,dict(kind="reference",checks=checks,aa_equal=True,valid=valid))
        else:
            assert all(set(f)=={"valid"} for f in t.values())
    ok=v["intact"] and all(t["valid"] for g in v["checks"].values() for t in g.values())
    assert ok==v["valid"]
    return ok


def plan(t):
    assert t["kind"]=="time" and t["wall_s"]>0 and len(t["order"])==BLOCKS
    assert set(t["samples"])==set(PHASES)
    for v in t["order"]:
        assert len(v)==len(PHASES)*len(ARMS)
        assert set(w[0] for w in v)==set(PHASES)
        for j in range(0,len(v),len(ARMS)):
            batch=v[j:j+len(ARMS)]
            assert len({ph for ph,k in batch})==1 and {k for ph,k in batch}==set(ARMS)
    return {p:[[k for ph,k in t if ph==p] for t in t["order"]] for p in PHASES}


def values(phase,samples,order):
    n=1 if phase=="original" else length(phase)
    assert len(order)==BLOCKS and set(samples)==set(ARMS)
    assert all(sorted(z)==sorted(ARMS) for z in order)
    x,aa,y=(np.asarray(samples[k],dtype=float)/n for k in ARMS)
    assert len(x)==len(y)==len(aa)==BLOCKS
    first=np.array([g.index("old")<g.index("new") for g in order])
    assert 0<int(first.sum())<BLOCKS
    noise=pair(x,aa)
    ratio=y/x
    return dict(**pair(x,y),strict_lo=bound(ratio,FAMILY),sign_lo=bound(ratio,2),
                sign_hi=-bound(-ratio,2),aa=noise["ratio"],aa_us=noise["delta"],aalo=noise["lo"],
                stable=int(1/1.05<=noise["ratio"]<=1.05 or abs(noise["delta"])<2),
                old_values=len(set(x)),new_values=len(set(y)),distinct=max(len(set(x)),len(set(y))),
                first=int(first.sum()),old_first=float(np.median(ratio[first])),
                new_first=float(np.median(ratio[~first])))


def parse(root,file,study,r,builds,checks,smoke=False):
    raw=data(file)
    assert raw[0]["seed"]==seed(study,r)
    cfg=raw[1]
    assert cfg["kind"]=="configuration" and (cfg["source"],cfg["run"],cfg["smoke"])==(study,r,smoke)
    jobs=sequence(study,r)
    prs=sorted({q["pr"] for q in jobs})
    assert cfg["versions"]==prs and cfg["builds"]=={str(p):builds[study][p] for p in prs}
    paired={}
    for p in prs:
        original=data(root/study/f"{p}-{r}.jsonl.gz")
        paired.update(source(original,builds[study][p],study,p,r))
    parts=by(raw[2:-2],("position",))
    assert list(parts)==[(j,) for j in range(len(jobs))]
    invalid=[]
    for j,q in enumerate(jobs):
        p,i=q["pr"],q["index"]
        part=parts[j,]
        key=dict(pr=p,index=i,run=r,position=j)
        assert all(all(z[k]==v for k,v in key.items()) for z in part)
        assert part[0]["draw"]==DESIGNS[study].draw(q,r)
        case,meta,timer=paired[p,i]
        matches(study,q,part,case,meta)
        a1,a2=part[2],part[-2]
        assert [a1["stage"],a2["stage"]]==["before","after"]
        pre,post=quality(study,q,a1),quality(study,q,a2)
        counted=pre and not smoke
        assert [x["kind"] for x in part]==(["case","setup","check"]+(["time"] if counted else [])+["check","finish"])
        ok=pre and post
        assert part[-1]["valid"]==ok and part[-1]["elapsed"]>0
        if not ok:
            invalid.append([p,i])
        tags=dict(study=study,**key,op=q["op"],dev=q["dev"],ip=int(part[0]["payload"].get("inplace",0)))
        checks.append(dict(**tags,valid=int(ok),matched_nodes=int(meta is not None),matched_inputs=1,
                           primary_valid=int(timer is not None),tests=12,wall_s=part[-1]["elapsed"]))
        if smoke:
            continue
        if counted:
            t=part[3]
            schedules=plan(t)
        for ph in (*PHASES,"original"):
            measured=(timer is not None) if ph=="original" else ok
            z=dict(**tags,phase=ph,valid=int(measured))
            if measured:
                if ph=="original":
                    z.update(values(ph,timer["samples"],timer["order"]))
                else:
                    z.update(values(ph,t["samples"][ph],schedules[ph]))
            yield z
    assert raw[-2]["kind"]=="complete" and (raw[-2]["n"],raw[-2]["invalid"])==(len(jobs),invalid)


def preflight(folder,studies=tuple(DESIGNS)):
    builds=manifest(RESULTS)
    for study in studies:
        checks=[]
        assert not list(parse(RESULTS,folder/f"{study}-0.jsonl.gz",study,0,builds,checks,True))
        assert len(checks)==len(workload(study))
        print("Grouped",study,len(checks),"cases",sum(z["tests"] for z in checks),
              "checks",sum(not q["valid"] for q in checks),"invalid",flush=True)
