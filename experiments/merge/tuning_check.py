"""Audit the nine-way intervention, including the unchanged attention inputs."""
from itertools import product
from math import isfinite

from experiments.pilot.assets import HASHES
from .backend_check import accuracy,hexdigest
from .backend_check import decode as launches
from .backend_design import BLOCKS,documents
from .backend_source import records
from .graph_report import by
from .stats import data,flatten_hw
from .tuning_design import ARMS,SCOPE,WARPS,decode,schedule,seed


def check_plan(t,q):
    ph=t["phase"]
    logs=t["trace"]
    a=launches(logs)
    count=q["layers"] if ph=="full" else 1
    assert logs["calls"]==dict(write=count,paged=count,reduce=count)
    w=decode(t["arm"])[1]
    assert a["paged",q["kv"],4,1,0]==a["reduce",1,q["heads"],1,0]==count
    row,=[k for k in logs["launch"] if k.startswith("paged/")]
    assert int(row.split("/")[-2])==32*w
    return dict(phase=ph,arm=t["arm"],warps=w,threads=32*w,shared=int(row.split("/")[-1]),
                nodes=logs["nodes"],layers=count,other=logs["other"])


def proof(x,z):
    label=x["arm"]
    _,w=decode(label)
    exact=x["same"]["exact"]
    assert x["out"]!=z["old"+str(w)]["out"] or exact
    assert x["out"]!=z["old4"]["out"] or x["origin"]["exact"]
    assert hexdigest(x["out"]) and hexdigest(x["ref"])
    for k in ("same","origin","stock"):
        accuracy(x[k],x["phase"])
    ok=all(x[k] for k in ("before","terminal","after")) and exact and x["stock"]["valid"] and x["origin"]["valid"]
    assert x["valid"]==ok
    return dict(arm=label,warps=w,valid=int(ok),same=int(exact),exact4=int(x["origin"]["exact"]),
                reference_exact=int(x["stock"]["exact"]),top=x["stock"]["top"],
                top4=x["origin"]["top"],rel=x["stock"]["relative"],rel4=x["origin"]["relative"],
                maximum=x["origin"]["max_abs"],output=x["out"],reference=x["ref"],
                matched=int(x["before"] and x["terminal"] and x["after"]))


def edges(t,qty):
    trace=t["traces"]
    assert set(trace)=={s+str(w) for s,w in product(("old","new"),WARPS)}
    assert all(len(z)==qty and all(len(a)==2 and all(hexdigest(h) for h in a) for a in z)
               for z in trace.values())
    pairs=[("old"+str(w),"new"+str(w)) for w in WARPS]
    pairs.extend((s+"4",s+str(w)) for s in ("old","new") for w in WARPS[1:])
    for before,after in pairs:
        z=list(enumerate(zip(trace[before],trace[after],strict=True)))
        ix=[i for i,(a,b) in z if a[0]!=b[0]]
        outputs=[i for i,(a,b) in z if a[1]!=b[1]]
        equal_input=[i for i,(a,b) in z if a[0]==b[0] and a[1]!=b[1]]
        assert not ix or outputs and min(ix)>min(outputs)
        assert not outputs or equal_input and min(outputs)==min(equal_input)
        yield dict(start=before,end=after,input_diffs=len(ix),output_diffs=len(outputs),
                   first_input=min(ix,default=-1),first_output=min(outputs,default=-1),
                   same_input_different_result=len(equal_input))


def parse(path,k,r,smoke=False):
    rows=data(path)
    head,info=rows[:2]
    assert head["seed"]==seed(k,r) and info["source"]==records() and info["smoke"]==smoke
    assert tuple(info["warps"])==WARPS and info["corpus"]==HASHES["data.zip"]
    assert all(x["other"]==0 for x in flatten_hw(rows))
    assert all(t["model"]==k and t["run"]==r for t in rows[1:-1])
    assert rows[-2]["kind"]=="end"
    IDs={int(v["request"]):v for v in documents() if int(v["run"])==r}
    cases=by(rows[2:-2],("index",))
    sched=schedule(k,r)
    assert list(cases)==[(q["index"],) for q,_ in sched]
    facts,checks,obs,layers=[],[],[],[]
    for q,perm in sched:
        indices=perm[:1] if smoke else perm
        group=cases[q["index"],]
        meta=dict(model=k,run=r,n=q["n"],index=q["index"])
        assert group[0]["params"]==q and group[0]["order"]==indices
        plans=group[1:1+len(SCOPE)*len(ARMS)]
        assert {(t["phase"],t["arm"]) for t in plans}==set(product(SCOPE,ARMS))
        assert all(t["kind"]=="capture" for t in plans)
        facts.extend(dict(**meta,**check_plan(t,q)) for t in plans)
        reqs=by(group[len(plans)+1:],("request",))
        assert [i for (i,) in reqs]==indices
        for i in indices:
            items=reqs[i,]
            req=items[-1]
            assert req["kind"]=="request" and req["id"]==IDs[i]["doc"] and req["document"]==IDs[i][k]
            args=dict(**meta,request=i,doc=req["id"],prefix=req["prefix"],inputs=req["inputs"])
            seq,=[u for u in items if u["kind"]=="layers"]
            layers.extend(dict(**args,**t) for t in edges(seq,q["layers"]))
            for ph in SCOPE:
                g=[v for v in items if v.get("phase")==ph]
                z={v["arm"]:v for v in g if v["kind"]=="check"}
                assert len(g)==len(ARMS)+int(not smoke) and set(z)==set(ARMS)
                assert len({v["ref"] for v in z.values()})==1
                checks.extend(dict(**args,phase=ph,**proof(x,z)) for x in z.values())
                if not smoke:
                    t=g[0]
                    assert t["kind"]=="time" and t["inner"]==1 and t["prep"] is None
                    assert len(t["order"])==BLOCKS[ph] and all(sorted(u)==sorted(ARMS) for u in t["order"])
                    assert set(t["samples"])==set(ARMS)
                    assert all(len(v)==BLOCKS[ph] and all(isfinite(y) and y>0 for y in v)
                               for v in t["samples"].values())
                    obs.append(dict(**args,phase=ph,samples=t["samples"],valid={a:v["valid"] for a,v in z.items()}))
    return facts,checks,obs,layers
