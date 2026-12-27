"""Verify #3465 and #3510 reachability, correctness and paired observations without CUDA."""
from collections import Counter
import json
from math import isfinite

from experiments.pilot.assets import CORPUS,HASHES

from .backend_design import (BLOCKS,CASES,FULL,LABELS,LIMITS,LOCAL,MODELS,PAGE,REPS,assignment,
                             cdiv,definition,documents,order,request_order,seed)
from .backend_source import records
from .backend_integrity import PARTIAL,failure,integrity
from .build import HERE
from .flash_tiles_check import hexdigest
from .graph_report import by
from .lm_frame import digest
from .stats import data,pair

FILES=("BACKEND.md","backend.py","backend_call.py","backend_grid.csv","backend_docs.csv",
       "backend_source.py","backend_sources.csv","backend_design.py","score_path_assets.py",
       "score_path_models.csv","score_path_call.py","lm_frame.py","lm_design.py","lm.py",
       "lm_inputs.py","driver_graph.py")
EXTRA={"local":(("new","restore"),),"full":(("new","restore"),("stock","old"),("stock","new"),
                                            ("first","new"),("half","new"))}


def contrasts(phase):
    return tuple(("old",v) for v in LABELS[phase] if v!="old")+EXTRA[phase]


def expect(q,ph,arm):
    assert arm in LABELS[ph]
    if arm=="stock":
        return Counter()
    prefill=q["q"]>1
    amount=q["layers"] if ph=="full" else 1
    out=Counter()
    for label in assignment(arm,amount):
        out["write",q["kv"],1 if not prefill else cdiv(q["q"],PAGE)+1,1,0]+=1
        if prefill:
            w=128 if q["pr"]==3465 and label=="old" else 256
            out["flash",cdiv(q["q"],128),q["heads"],1,w]+=1
            out["flat",q["pages"],1,q["kv"],0]+=1
        else:
            groups=64 if q["pr"]==3510 and label=="new" else 4
            out["paged",q["kv"],groups,1,0]+=1
            out["reduce",1,q["heads"],1,0]+=1
    return out


def decode(plan):
    hits=Counter()
    raw=Counter()
    for text,amount in plan["launch"].items():
        name,*fields=text.split("/")
        x,y,z,threads,mem=map(int,fields)
        assert min(x,y,z,amount)>0 and threads%32==0 and 32<=threads<=1024 and 0<=mem<=166912
        hits[name]+=amount
        raw[name,x,y,z,threads if name=="flash" else 0]+=amount
    assert plan["calls"]==dict(hits)
    assert plan["nodes"]>=sum(hits.values()) and hexdigest(plan["other"])
    return raw


def verify_plans(q,t):
    assert set(t["plans"])==set(LABELS) and set(t["trace"])==set(FULL)
    for arm,hist in t["trace"].items():
        assert hist==([] if arm=="stock" else list(assignment(arm,q["layers"])))
    for ph,arms in LABELS.items():
        group=t["plans"][ph]
        assert set(group)==set(arms)
        assert group["old"]["launch"]==group["aa"]["launch"]
        for arm in arms:
            plan=group[arm]
            trial=decode(plan)
            expected=expect(q,ph,arm)
            assert trial==expected,(q,ph,arm,trial,expected)
            yield dict(phase=ph,arm=arm,nodes=plan["nodes"],launch=json.dumps(plan["launch"],sort_keys=True),
                       other=plan["other"],**{s:plan["calls"].get(s,0) for s in ("flash","paged","flat","write","reduce")})


def accuracy(row,ph):
    ok=row["finite"]
    if ok:
        assert all(0<=row[k] and isfinite(row[k]) for k in ("max_abs","relative","fraction"))
        assert not row["exact"] or row["max_abs"]==row["relative"]==row["fraction"]==0
    else:
        assert not row["exact"]
    assert (row["top"] is None)==(ph=="local")
    assert row["valid"]==(ok and row["relative"]<=LIMITS[ph])


def validate(q,t,u,ph,partial=None):
    arms=LABELS[ph]
    assert (t["kind"],u["kind"])==("checks","replay") and t["phase"]==u["phase"]==ph
    new="terminal" in u
    z=t["quality"]
    assert set(z)==set(arms)
    flags=t["before"],u.get("terminal",dict.fromkeys(arms,True)),u["after"]
    assert all(set(v)==set(arms) and all(type(f)==bool for f in v.values()) for v in flags)
    if not new:
        assert z["old"]==z["aa"] and all(all(v.values()) for v in flags)
        if ph=="full":
            assert t["reference"]==z["stock"]["output"]
    else:
        assert set(u["decisions"])==set(arms)
    for a,v in z.items():
        assert hexdigest(v["output"]) and hexdigest(t["reference"])
        for tag,ref in (("stock",t["reference"]),("old",z["old"]["output"])):
            accuracy(v[tag],ph)
            assert not (ref==v["output"] and not v[tag]["exact"])
        status=integrity(q,ph,a,v,*flags,bool(partial) and failure(t,ph))
        if new:
            assert status==u["decisions"][a]
        else:
            if (a!="stock" and not q["active"]) or (q["pr"]==3510 and a=="restore"):
                assert v==z["old"]
            assert status["direct_match"] and status["replay_ok"] and not status["prior_failure"]
        yield dict(phase=ph,arm=a,output=v["output"],reference=t["reference"],**status,
                   **{ref+"_"+attr:x for ref in ("stock","old") for attr,x in v[ref].items()})


def timer(t,ph,tests):
    assert t["kind"]=="time" and t["phase"]==ph and t["prep"] is None and t["inner"]==1
    assert len(t["order"])==BLOCKS[ph] and t["wall_s"]>0
    v=t["samples"]
    assert all(sorted(z)==sorted(LABELS[ph]) for z in t["order"])
    assert set(v)==set(LABELS[ph])==set(tests)
    assert all(len(a)==BLOCKS[ph] for a in v.values())
    noise=pair(v["old"],v["aa"])
    for first,last in contrasts(ph):
        selected={first,last,"aa","old"}
        good=min(tests[a]["valid"] for a in selected)
        pred=int(good and all(tests[a]["old_top"] and tests[a]["stock_top"] for a in selected)) if ph=="full" else ""
        est=pair(v[first],v[last])
        yield dict(phase=ph,base=first,arm=last,valid=good,pred=pred,
                   exact=int(tests[first]["output"]==tests[last]["output"]),**est,
                   aa=noise["ratio"],aa_delta=noise["delta"],wall=t["wall_s"])


def parse(path,k,r,smoke=False):
    raw=data(path)
    env,info=raw[:2]
    initial=env["digest"]["backend.py"]=="ae63e16f4224b6f9fddcea479ddd8b5802eed71e7fce6d6dbb386ad6ae4e4be0"
    assert not initial or (r==0 and (smoke or k=="q3"))
    include=FILES if initial else (*FILES,"backend_integrity.py","BACKEND_RECORD.md")
    for f in include:
        src=HERE/"provenance/backend_initial" if initial and f=="backend.py" else HERE
        assert env["digest"][f]==digest((src/f).read_bytes()),f
    assert info.get("partial") is None or (info["partial"]==PARTIAL and k=="qwen" and r==0 and not smoke)
    assert env["seed"]==seed(k,r)
    assert (info["model"],info["run"],info["smoke"])==(k,r,smoke)
    assert info["source"]==records() and info["model_info"]==definition(k)
    assert (info["page"],info["limits"])==(PAGE,LIMITS)
    assert (tuple(info["corpus"]),info["data"],info["task"])==(CORPUS,HASHES["data.zip"],"vcsum")
    assert all(hexdigest(h) for h in info["metadata"].values())
    docs={int(v["request"]):v for v in documents() if int(v["run"])==r}
    menu=order(k,r)
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(menu)
    grouped=by(raw[2:-2],("position",))
    assert len(grouped)==len(menu)
    graph,tests,ids,pairs=[],[],[],[]
    total=0
    for pos,q in enumerate(menu):
        key=dict(model=k,pr=q["pr"],run=r,index=q["index"])
        part=grouped[pos,]
        assert all(all(x[j]==v for j,v in key.items()) for x in part)
        z,c,last=part[0],part[1],part[-1]
        assert z["kind"]=="case" and z["params"]==q and c["kind"]=="capture"
        assert 0<c["allocated"]<=last["peak"] and last["seconds"]>0 and last["kind"]=="end"
        assert z["order"]==request_order(k,r,q["n"],q["q"])[:1 if smoke else REPS]
        graph.extend(dict(**key,**v) for v in verify_plans(q,c))
        batches=by(part[2:-1],("request",))
        assert list(batches)==[(v,) for v in z["order"]]
        failed=0
        for i in z["order"]:
            base=dict(**key,request=i,doc=docs[i]["doc"])
            batch=batches[i,]
            x,y=batch[0],batch[-1]
            assert x["kind"]=="request" and y["kind"]=="finish" and y["inputs"]
            assert x["document"]==docs[i][k] and x["doc"]==base["doc"]
            assert sorted(x["phases"])==sorted(LABELS)
            assert all(hexdigest(x[h]) for h in ("prefix","inputs","history"))
            if not q["prefix"]:
                assert x["history"]==digest(b"")
            if q["n"]==63:
                assert x["prefix"]==docs[i][k+"_63"]
            if q["n"]==9216:
                assert x["prefix"]==docs[i][k]
            ids.append(dict(**base,peak=last["peak"],elapsed=last["seconds"],position=pos,
                       token_digest=x["prefix"],inputs=x["inputs"],history=x["history"]))
            step=2 if smoke else 3
            assert len(batch)==2+step*len(LABELS)
            bad=0
            for j,ph in enumerate(x["phases"]):
                first=1+j*step
                assert ("terminal" in batch[first+step-1])!=initial
                checks={v["arm"]:v for v in validate(q,batch[first],batch[first+step-1],ph,info.get("partial"))}
                tests.extend(dict(**base,**v) for v in checks.values())
                bad+=sum(1-v["valid"] for a,v in checks.items() if a!="stock")
                if not smoke:
                    pairs.extend(dict(**base,**v) for v in timer(batch[first+1],ph,checks))
            assert bad==y["failed"]
            failed+=bad
        assert failed==last["failed"]
        total+=failed
    assert total==raw[-2]["failed"]
    return graph,tests,ids,pairs
