"""Check split assignment, metadata, historical inputs and both timing lengths on CPU."""
from collections import Counter
from math import isfinite

from .backend_check import accuracy, decode, hexdigest
from .backend_design import documents
from .backend_source import records
from .decode_split_design import (BASE,BLOCKS,FAMILY,MODELS,REPEATS,schedule,seed,setting,variants)
from .design import read
from .graph_report import by
from .stats import data,flatten_hw


def allocation(k):
    return "new" if k in (*FAMILY,"bb") else "old" if k=="aa" else k


def facts(q,entry):
    parts=entry["plans"]
    labels=variants(q["n"])
    assert set(parts)==set(labels) and entry["bytes"]>0
    assert tuple(entry["children"])==REPEATS and entry["edges"]==[0,15]
    assert parts["old"]==parts["aa"] and parts["new"]==parts["bb"]
    for name in labels:
        p=parts[name]
        spec=setting(q["n"],name)
        assert all(p[k]==v for k,v in spec.items())
        assert p["allocation"]==allocation(name)
        assert p["pitch"]==spec["s"]*(q["width"]+2)
        plan=p["plan"]
        assert plan["nodes"]==2 and decode(plan)==Counter({
            ("paged",q["kv"],p["grid"],1,0):1,("reduce",1,q["heads"],1,0):1})
        obs={}
        for v in plan["launch"]:
            key,x,y,z,t,m=v.split("/")
            obs[key+"_threads"]=int(t)
            obs[key+"_shared"]=int(m)
        yield dict(arm=name,allocation=p["allocation"],pitch=p["pitch"],**spec,**obs)


def inspect_checks(t,calls,bs):
    seq=[q for q in bs if q["kind"]=="check"]
    assert len(seq)==4
    assert sorted((q["stage"],q["copies"]) for q in seq)==[("after",1),("after",16),("before",1),("before",16)]
    passed={}
    outputs=t["outputs"]
    assert set(outputs)==set(allocation(a) for a in calls)
    assert all(set(q["arms"])==set(calls) for q in seq)
    flags=bs[-1]["terminal"]
    assert set(flags)==set(outputs)
    assert all(hexdigest(t[k]) for k in ("reference","inputs","history","page_digest"))
    for k in calls:
        u=allocation(k)
        info=outputs[u]
        accuracy(info["stock"],"local")
        accuracy(info["old"],"local")
        assert hexdigest(info["output"])
        same=all(q["arms"][k]["exact"] for q in seq)
        guards=all(q["arms"][k]["neutral"] for q in seq)
        exact=info["old"]["exact"]
        assert info["output"]!=outputs["old"]["output"] or exact
        # All four variants share the 64-term anchor. Every sequential
        # check compares to that anchor, including the shorter reductions.
        valid=same and guards and flags[u] and info["stock"]["valid"] and info["old"]["valid"]
        if k in ("undo","old","aa"):
            valid&=exact
        passed[k]=dict(arm=k,after=int(flags[u]),exact=int(same),metadata=int(guards),paired_exact=int(exact),
                       output=info["output"],relative=info["old"]["relative"],reference=t["reference"],
                       stock_relative=info["stock"]["relative"],valid=int(valid))
    assert bs[-1]["valid"]==all(v["valid"] for v in passed.values())
    yield from passed.values()


def samples(t,calls):
    assert t["blocks"]==len(t["order"])==BLOCKS and t["wall_s"]>0
    assert set(t["samples"])==set(map(str,REPEATS))
    n=len(calls)
    for v in t["order"]:
        assert len(v)==n*2
        for g in (v[:n],v[n:]):
            assert len(set(m for m,k in g))==1 and set(k for m,k in g)==set(calls)
        assert {v[0][0],v[n][0]}==set(REPEATS)
    total=0
    for count in REPEATS:
        seq=t["samples"][str(count)]
        assert set(seq)==set(calls) and all(len(a)==BLOCKS for a in seq.values())
        assert all(0<d and isfinite(d) for a in seq.values() for d in a)
        total+=sum(sum(a) for a in seq.values())
        yield count,{k:[v/count for v in a] for k,a in seq.items()}
    assert total/1e6<t["wall_s"]*1.001


def parse(folder,k,r,smoke=False):
    raw=data(folder/f"{k}-{r}.jsonl.gz")
    init,info=raw[:2]
    assert init["seed"]==seed(k,r) and info["source"]==records() and info["model"]==k
    assert info["smoke"]==smoke and info["run"]==r
    assert tuple(info["repeats"])==REPEATS and info["blocks"]==BLOCKS
    assert all(w["other"]==0 for w in flatten_hw(raw))
    inputs={int(t["request"]):t for t in documents() if int(t["run"])==r}
    cases=by(raw[2:-1],("position",))
    selection=schedule(k,r,smoke)
    assert len(cases)==len(selection)
    control,proof,obs=[],[],[]
    for pos,(q,requests) in enumerate(selection):
        e=cases[pos,]
        keys=dict(model=k,run=r,index=q["index"],n=q["n"])
        calls=variants(q["n"])
        assert all(all(t[j]==v for j,v in keys.items()) for t in e)
        header,capture,tail=e[0],e[1],e[-1]
        assert [v["kind"] for v in (header,capture,tail)]==["case","capture","case_end"]
        assert header["params"]==q and header["order"]==requests
        assert tail["peak"]>=capture["bytes"] and tail["wall_s"]>0
        control.extend(dict(**keys,**y) for y in facts(q,capture))
        batches=by(e[2:-1],("request",))
        assert [i for i, in batches]==requests
        for j in requests:
            batch=batches[j,]
            x=batch[0]
            last=batch[-1]
            expected=["request","check","check"]+([] if smoke else ["time"])+["check","check","finish"]
            assert [t["kind"] for t in batch]==expected
            assert x["id"]==inputs[j]["doc"] and x["document"]==inputs[j][k]
            assert hexdigest(x["prefix"]) and last["intact"]
            common=dict(**keys,request=j,doc=x["id"],token_digest=x["prefix"],history=x["history"],
                        inputs=x["inputs"],page_digest=x["page_digest"],from_backend=int(q["n"] in BASE))
            proof.extend(dict(**common,**t) for t in inspect_checks(x,calls,batch))
            if not smoke:
                for count,v in samples(batch[3],calls):
                    obs.append(dict(**keys,request=j,copies=count,valid=int(last["valid"]),samples=v))
    return control,proof,obs


def match(proofs,ids,checks):
    key=("model","run","index","request")
    def join(row):
        return tuple(str(row[k]) for k in key)
    inputs={join(t):t for t in ids}
    refs={(join(t),t["arm"]):t for t in checks if t["phase"]=="local"}
    for t in proofs:
        a=allocation(t["arm"])
        if not t["from_backend"]:
            continue
        q=inputs[join(t)]
        assert all(q[k]==t[k] for k in ("doc","inputs","history","token_digest"))
        if a not in ("old","new","undo"):
            continue
        anchor=refs[join(t),"restore" if a=="undo" else a]
        assert t["reference"]==anchor["reference"]
        assert t["output"]==anchor["output"],(join(t),a)
        t["matched_m2b"]=1
