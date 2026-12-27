"""Match historical captures and validate every transition without CUDA."""
from collections import Counter
from hashlib import sha256
import json
import math

from . import aten_check as a,lanes_check as l,lm_check as m
from .build import HERE,RESULTS
from .chain_check import manifest,source
from .graph_report import by
from .predecessor_design import (BLOCKS,BODY,COUNT,DESIGNS,
                                 conditions,ident,schedule,seed,sequence,workload)
from .stats import data


def validate(t,study,q):
    checks=t["checks"]
    assert set(checks)=={ident(p,k) for p,k in conditions()}
    if study in ("lm","aten"):
        # Cover all captures with actual same-body old comparisons.
        groups=(("old","aa","new"),("old","prior_old","prior_new"),("old","aa","bb"),
                ("old_old","old_aa","old_new"),("old_old","old_aa","old_bb"),
                ("new_old","new_aa","new_new"),("new_old","new_aa","new_bb"))
        assert set(checks)==set().union(*map(set,groups))
        for group in groups:
            v=dict(zip(("old","aa","new"),(checks[k] for k in group),strict=True))
            ok=all(item["valid"] for item in v.values())
            if study=="lm":
                m.check_receipts(q,{},dict(results=v,valid=ok,intact=True,stage=t["stage"]),[])
                continue
            assert all(w["valid"]==all(x["valid"] for x in w["receipts"]) for w in v.values())
            outputs={k:w["receipts"] for k,w in v.items()}
            equal=outputs["old"]==outputs["aa"]
            a.reference(q,dict(kind="reference",checks=outputs,aa_equal=equal,valid=(ok and equal)))
            assert equal or not t["valid"]
    else:
        assert study=="lanes" and all(set(w)=={"valid"} for w in checks.values())
    ok=t["intact"] and all(w["valid"] for w in checks.values())
    assert ok==t["valid"]
    return ok


def captures(study,q,c,z,case,meta):
    assert c["draw"]==case["draw"] and c["q"]==case["params"]==q
    extra=c["payload"]
    assert set(extra)==set(dict(aten=["layout","hashes"],lanes=["inplace","layout","meta"],lm=["meta"])[study])
    assert all(case[k]==v for k,v in extra.items()),(study,q["pr"],q["index"])
    assert z["allocated"]>0 and set(z["nodes"])==set(BODY)
    assert all(z["nodes"][k]==z["nodes"][side] for k,side in BODY.items())
    for k in ("old","new"):
        dict(aten=a.identify,lanes=l.identify,lm=m.identify)[study](q,k,z["nodes"][k])
        if meta is not None:
            signature=lambda t:Counter(json.dumps(v,sort_keys=True) for v in t["nodes"][k])
            assert signature(z)==signature(meta)


def timer(row,phase,plan):
    assert row["kind"]=="time" and row["phase"]==phase and row["wall_s"]>0
    assert row["order"]==plan and len(plan)==BLOCKS
    groups={ident(p,k) for p,k in plan[0]}
    assert len(groups)==COUNT[phase] and set(row["samples"])==groups
    for block in plan:
        assert len(block)==COUNT[phase] and {ident(p,k) for p,k in block}==groups
    assert all(len(v)==BLOCKS and all(y>0 and math.isfinite(y) for y in v) for v in row["samples"].values())


def parse(root,file,study,r,builds,checks,smoke=False):
    raw=data(file)
    cfg=raw[1]
    assert raw[0]["seed"]==seed(study,r)
    assert cfg["kind"]=="configuration" and (cfg["source"],cfg["run"],cfg["smoke"])==(study,r,smoke)
    for k in ("PREDECESSOR.md","predecessor_design.py","predecessor.py","chain_tasks.py"):
        assert raw[0]["digest"][k]==sha256((HERE/k).read_bytes()).hexdigest()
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
        case,meta,original=paired[p,i]
        order,phases,plan=schedule(study,q,r)
        first,setup,v=part[:3]
        assert first["draw"]==DESIGNS[study].draw(q,r) and first["capture"]==order and first["phases"]==phases
        captures(study,q,first,setup,case,meta)
        assert (v["stage"],part[-2]["stage"])==("before","after")
        pre,post=validate(v,study,q),validate(part[-2],study,q)
        counted=pre and not smoke
        assert [x["kind"] for x in part]==(["case","setup","check"]+(["time"]*4 if counted else [])+["check","finish"])
        ok=pre and post
        assert part[-1]["valid"]==ok and part[-1]["elapsed"]>0
        if not ok:
            invalid.append([p,i])
        tags=dict(study=study,**key,op=q["op"],dev=q["dev"],ip=int(first["payload"].get("inplace",0)))
        checks.append(dict(**tags,valid=int(ok),matched_nodes=int(meta is not None),matched_inputs=1,
                           primary_valid=int(original is not None),tests=2*len(list(conditions())),
                           allocated=setup["allocated"],wall_s=part[-1]["elapsed"]))
        if smoke:
            continue
        records={}
        if counted:
            for ph,t in zip(phases,part[3:-2],strict=True):
                timer(t,ph,plan[ph])
                if ok:
                    records[ph]=t
        if original is not None:
            assert len(original["order"])==BLOCKS and set(original["samples"])=={"old","aa","new"}
            records["original"]=original
        yield tags,records
    assert raw[-2]["kind"]=="complete" and (raw[-2]["n"],raw[-2]["invalid"])==(len(jobs),invalid)


def preflight(folder):
    builds=manifest(RESULTS)
    for study in DESIGNS:
        checks=[]
        assert not list(parse(RESULTS,folder/f"{study}-0.jsonl.gz",study,0,builds,checks,True))
        assert len(checks)==len(workload(study))
        print("Predecessor",study,len(checks),"cases",sum(z["tests"] for z in checks),
              "checks",sum(not q["valid"] for q in checks),"invalid",flush=True)
