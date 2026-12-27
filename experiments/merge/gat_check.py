"""P. Reconstruct Cora request plans, trace invocations and validate all timings."""
from math import isfinite

import numpy as np

from .build import RESULTS
from .gat_assets import INDEX,check
from .gat_design import ROUNDS,arms,counters,phases,seed,sequence
from .graph_report import by
from .snap_check import builds
from .snap_design import grid
from .snap_sources import digest
from .stats import bound,data,pair

FAMILY=2*2*16*5


def scopes(q,p):
    if p=="coo":
        return []
    soft=dict(caller="softmax",shape=[q["n"],4],dtype="torch.float32",dim=0,known=None,same=True)
    ptr=dict(caller="ptr2index",shape=[q["n"]],dtype="torch.int64",dim=None,known=q["m"],same=True)
    return [ptr,soft,soft,ptr]*(1 if p=="module" else 3)


def setup(q,z):
    p=z["phase"]
    if p in ("index","ptr"):
        assert set(z["nodes"])==set(arms(p)) and z["nodes"]["old"]==z["nodes"]["aa"]
        etc={}
        for k,events in z["nodes"].items():
            assert (len(events)==1 if p=="index" else len(events)>=5)
            op,=[x for x in events if "compute_cuda_kernel" in x.get("kernel","")]
            assert op["kind"]==op["shared"]==op["status"]==0 and op["block"]==[512,1,1]
            assert op["grid"]==[grid(1 if k in ("old","aa") else 32,q["n"]),1,1]
            if p=="ptr" and k!="stock":
                assert ("after19" if k=="new" else "before19") in op["kernel"]
            etc[k]=[x for x in events if x!=op]
        assert all(t==etc["old"] for t in etc.values())
    else:
        assert z["shape"]==[q["n"],256 if p=="module" else 7]
        assert z["trace"]==scopes(q,p)
        assert z["counts"]=={k:counters(p,k) for k in arms(p)}
        if p=="module":
            assert z["cpu"] is None
        else:
            quality(p,z["cpu"])
    for k in arms(p):
        if p in ("index","ptr"):
            yield dict(arm=k,sites=1,supplied=int(p=="ptr"),switched=int(k=="new"),
                       nodes=len(z["nodes"][k]),graph=1)
        else:
            total,seen,after,known=z["counts"][k]
            assert seen.bit_count()==total
            yield dict(arm=k,sites=total,supplied=known.bit_count(),switched=after.bit_count(),
                       graph=0,nodes=None)


def quality(p,item):
    if p in ("index","ptr"):
        assert item["exact"]==item["valid"] and item["absolute"] is None and item["flips"] is None
        return item["valid"]
    assert all(isfinite(item[k]) and item[k]>=0 for k in ("relative","absolute"))
    assert item["exact"]==(item["absolute"]==0)
    if p=="module":
        assert item["flips"] is None
    else:
        assert item["flips"]>=0
    if item["valid"]:
        assert not item["flips"] and (item["absolute"]<=2e-4 or item["relative"]<=.0004)
    return item["valid"]


def result(a,b):
    a=np.array(a)
    b=np.array(b)
    diff=b-a
    ratio=b/a
    assert len(a)==len(b)==ROUNDS
    return dict(**pair(a,b),lower=bound(ratio,2),upper=-bound(-ratio,2),low_us=bound(diff,2),
                high_us=-bound(-diff,2),adj_lo=bound(ratio,FAMILY),adj_hi=-bound(-ratio,FAMILY))


def analyze(t,ok):
    phase=t["phase"]
    keys=arms(phase)
    schedule=t["order"]
    assert len(schedule)==ROUNDS and t["inner"]==1 and t["wall_s"]>0
    assert all(sorted(z)==sorted(keys) for z in schedule)
    local=phase in ("index","ptr")
    assert t["prep"]==("evict" if local else "synchronized")
    for name,key in ([("replay","samples")] if local else [("wall","samples"),("event","device")]):
        samples=t[key]
        assert set(samples)==set(keys)
        for k in keys[1:]:
            row=result(samples["old"],samples[k])
            first=np.array([v.index("old")<v.index(k) for v in schedule])
            ratio=np.array(samples[k])/np.array(samples["old"])
            assert 0<first.sum()<len(first)
            yield dict(arm=k,clock=name,valid=int(ok),old_first=int(first.sum()),
                       old_first_ratio=float(np.median(ratio[first])),
                       old_last_ratio=float(np.median(ratio[~first])),**row)


def parse(path,r,meta,checks,trace,smoke=False):
    check()
    raw=data(path)
    assert raw[0]["seed"]==seed(r)
    c=raw[1]
    assert c["kind"]=="configuration" and (c["pr"],c["run"],c["smoke"])==(43354,r,smoke)
    assert (c["validation"],c["test"],c["pyg"])==(406,808,"2.7.0")
    assert c["assets"]==digest(INDEX.read_bytes()) and c["bridge"]==meta[0] and c["builds"]==meta[1]
    tasks=sequence(r)
    parts=by(raw[2:-2],("pos",))
    assert list(parts)==[(pos,) for pos in range(len(tasks))]
    failed=[]
    for pos,q in enumerate(tasks):
        part=parts[pos,]
        a,b=part[0],part[-1]
        keys=dict(index=q["index"],run=r,pos=pos)
        assert all(all(z[k]==v for k,v in keys.items()) for z in part)
        assert a["kind"]=="case" and a["q"]==q
        assert b["kind"]=="finish" and b["elapsed"]>a["transfer"]>0
        groups=by(part[1:-1],("phase",))
        assert list(groups)==[(p,) for p in a["phases"]] and sorted(a["phases"])==sorted(phases(q))
        errors=[]
        for (p,),g in groups.items():
            assert [z["kind"] for z in g]==["setup"]+([] if smoke else ["time"])+["quality"]
            f,z=g[0],g[-1]
            tag=dict(**keys,phase=p)
            trace.extend(dict(**tag,**item) for item in setup(q,f))
            valid=True
            if f.get("cpu"):
                checks.append(dict(**tag,method="cpu",arm="stock",**f["cpu"]))
                valid=valid and f["cpu"]["valid"]
            for method in ("pre","post"):
                assert set(z[method])==set(arms(p))
                for k in arms(p):
                    item=z[method][k]
                    outcome=quality(p,item)
                    checks.append(dict(**tag,method=method,arm=k,**item))
                    valid=valid and outcome
            if not valid:
                errors.append(p)
            if not smoke:
                for row in analyze(g[1],valid):
                    yield dict(**tag,**row)
        assert b["failures"]==errors
        if errors:
            failed.append(q["index"])
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(tasks) and raw[-2]["failed"]==failed


def preflight(folder):
    checks,trace=[],[]
    assert not list(parse(folder/"cora-0.jsonl.gz",0,builds(RESULTS),checks,trace,True))
    assert len(checks)==396 and len(trace)==188
    print("Cora",len(checks),"checks",sum(not z["valid"] for z in checks),"invalid",len(trace),"paths")
