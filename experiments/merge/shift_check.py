"""Validate complete schedules and reconstruct the pairs on CPU."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from itertools import chain

from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_check import check_time
from .bias_design import weights
from .build import RESULTS
from .flat_catalog import VERSION
from .framework_check import check_result,validate,validate_manifest
from .shift_design import ARMS,CHANGES,DEPLOY,FULL,MODELS,PHASES,REPS,TYPES,assignments,images,levels,seed,sites
from .stats import data
from .vision_ops import imagesize
from .vtrace_check import statuses,valid_digest
from .vtrace_design import config


def collect(model,r,folder,scope,libs):
    raw=data(Path(folder)/f"{model}-{r}.jsonl.gz")
    env,h=raw[:2]
    assert env["seed"]==seed(model,r,scope)
    assert h["model"]==model and h["kind"]=="model" and h["run"]==r and h["smoke"]==(r==3)
    assert h["ids"]==images(r,scope) and h["libraries"]==libs
    assert h["corpus"]==CORPUS_HASH and h["timm"]==VERSION and h["weights"]==weights(model)
    assert h["config"]["input_size"]==[3,imagesize(model),imagesize(model)]
    assert h["cudnn"]>0 and raw[-2]["kind"]=="complete"
    return iter(raw[2:-2])


def check(t,event,**fields):
    assert t["kind"]==event,(t["kind"],event)
    for k,v in fields.items():
        assert t[k]==v,(k,t[k],v)
    return t


def job(model,r,folder,libs):
    body=collect(model,r,folder,False,libs)
    rows=sites(model)
    lookup={v["site"]:v for v in rows}
    seen=set()
    for _ in TYPES:
        head=check(next(body),"observed",model=model,run=r,sites=list(lookup))
        dt=head["dtype"]
        assert dt in TYPES and dt not in seen
        seen.add(dt)
        group=dict(model=model,run=r,dtype=dt)
        assert head["logits"]==head["repeat"] and set(map(int,head["tensors"]))==set(lookup)
        valid_digest(head["image"])
        visits=set()
        count=0
        for _ in rows:
            op=check(next(body),"operands",**group)
            i=op["site"]
            assert i not in visits
            visits.add(i)
            t=lookup[i]
            marks={int(p):m for p,m in op["marks"].items()}
            a=head["tensors"][str(i)]
            assert set(marks)==set(levels(t,CHANGES[0]))
            assert marks[t["native"]]["x"]==a["operand"] and marks[0]["x"]==a["before"]
            assert bool(a["indicator"])==(t["role"]!="none")
            assert len({v["x"] for v in marks.values()})==len(marks)
            for v in marks.values():
                valid_digest(v["x"])
                valid_digest(v["gold"])
                assert v["rows"]<=v["below"]<=t["m"]*t["n"]
            done=set()
            for _ in CHANGES:
                info=check(next(body),"capture",site=i,**group)
                p=info["pr"]
                assert p in CHANGES and p not in done
                done.add(p)
                q=dict(**group,site=i,pr=p)
                cfg=config(dict(t,op="softmax"),p,dt,1)
                choices=levels(t,p)
                assert info["params"]==cfg and list(choices)==info["levels"]
                init=statuses(cfg,info["initial"])
                assert init["status"]=="ready"
                valid={}
                for _ in choices:
                    x=check(next(body),"check",guards=True,intact=True,**q)
                    level=x["penalty"]
                    assert level in choices and level not in valid
                    assert set(x["quality"])==set(ARMS)==set(x["hashes"])
                    ok=check_result(cfg,x["quality"],None)
                    assert x["valid"]==(x["duplicate"] and x["replay"] and ok)
                    for val in x["hashes"].values():
                        valid_digest(val)
                    if x["valid"]:
                        assert x["hashes"]["old"]==x["hashes"]["aa"]
                    valid[level]=x
                    count+=1
                used=[j for j,z in valid.items() if z["valid"]]
                times={}
                for _ in PHASES:
                    u=next(body)
                    phase=u["phase"]
                    assert phase in PHASES and phase not in times
                    pairs=[f"{j}_{a}" for j in used for a in ARMS]
                    z={}
                    if r!=3 and used:
                        check(u,"time",**q)
                        z=check_time(u,pairs,phase,PHASES[phase],1,31)
                        u=next(body)
                    check(u,"after",phase=phase,verified=sorted(used),stable_address=True,**q)
                    times[phase]={level:{a:z[f"{level}_{a}"] for a in ARMS} for level in used} if z else {}
                metadata=dict(q,role=t["role"],partner=t["partner"],m=t["m"],n=t["n"],
                              excluded=t["excluded"],native=t["native"],image=head["image"],
                              before=a["before"],indicator=a["indicator"],old=init["old_launch"],new=init["new_launch"])
                yield metadata,valid,times,marks
        check(next(body),"finished",cells=count,**group)
    assert next(body,None) is None


def nodes(raw,traces,rows,arm):
    observed=Counter(dict(raw["signatures"]))
    expected=Counter()
    for s in rows:
        g=traces[str(s["site"])][assignments(s,arm)]
        expected.update(json.dumps(q,sort_keys=True) for q in g)
    assert expected==dict(raw["expected"]) and not expected-observed
    assert sum(observed.values())==raw["nodes"] and sum((observed-expected).values())==raw["outside"]
    return observed-expected


def request(body,q,rows,smoke):
    rec={}
    for _ in (100,64):
        t=check(next(body),"check",**q)
        k=t["penalty"]
        assert k in (64,100) and k not in rec
        assert set(t["calls"])==set(t["parent"])==set(t["reference"])==set(DEPLOY)
        assert set(t["outputs"])==set(DEPLOY)|{"native"}
        assert t["outputs"]["aa"]==t["outputs"]["old"]
        for a in DEPLOY:
            u=t["calls"][a]
            assert u["count"]==len(rows) and u["passed"]==bool(not u["failures"])
            for d,b in (("reference","native"),("parent","old")):
                c=t[d][a]
                assert c["exact"]==(t["outputs"][a]==t["outputs"][b])
        rec[k]=t
    image=check(next(body),"image",**q)
    valid_digest(image["image"])
    assert set(image["same"])==set(DEPLOY)|{"native"}
    for arm,c in image["same"].items():
        assert c["exact"]==(rec[64]["outputs"][arm]==rec[100]["outputs"][arm])
    z={}
    if not smoke:
        u=check(next(body),"time",**q)
        names=[f"{p}_{a}" for p in rec for a in DEPLOY]
        samples=check_time(u,names,"full",None,1,21)
        z={p:{a:samples[f"{p}_{a}"] for a in DEPLOY} for p in rec}
    check(next(body),"after",guards=True,stable=True,**q)
    return image,rec,z


def whole(model,r,folder,libs):
    body=collect(model,r,folder,True,libs)
    rows=sites(model)
    seen=set()
    for _ in FULL:
        t=check(next(body),"paths",model=model,run=r)
        pr=t["pr"]
        assert pr in FULL and pr not in seen
        seen.add(pr)
        fields=dict(model=model,run=r,pr=pr)
        traces=t["signatures"]
        assert set(map(int,traces))=={t["site"] for t in rows}
        for s in rows:
            validate(config(dict(s,op="softmax"),pr,"f16",1),traces[str(s["site"])])
        plan=set()
        baseline=None
        for _ in DEPLOY:
            g=check(next(body),"graph",**fields)
            arm=g["arm"]
            assert arm in DEPLOY and arm not in plan
            plan.add(arm)
            ext=nodes(g,traces,rows,arm)
            assert baseline is None or ext==baseline
            baseline=ext
        check(next(body),"prepared",**fields)
        visits=set()
        for _ in range(1 if r==3 else REPS):
            first=next(body)
            j=first["request"]
            assert 0<=j<REPS and j not in visits
            visits.add(j)
            q=dict(**fields,request=j)
            image,rec,z=request(chain([first],body),q,rows,r==3)
            yield q,image,rec,z
        check(next(body),"end",**fields)
    assert next(body,None) is None


def preflight(folder,model,scope,r=3):
    libs=validate_manifest()
    count=Counter()
    if scope:
        for q,image,rec,z in whole(model,r,folder,libs):
            for k,t in rec.items():
                for a,x in t["parent"].items():
                    count["checked"]+=1
                    count["not_identical"]+=not image["same"][a]["exact"]
                    count["invalid"]+=not (t["calls"][a]["passed"] and x["top"] and x["finite"] and x["rel_l2"]<=.005)
    else:
        for _,valid,_,_ in job(model,r,folder,libs):
            count.update("ready" if v["valid"] else "invalid" for v in valid.values())
    return count


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--scope",action="store_true")
    p.add_argument("--run",type=int,default=3)
    a=p.parse_args()
    for model in (a.model,) if a.model else MODELS:
        print(model,preflight(a.folder,model,a.scope,a.run))
