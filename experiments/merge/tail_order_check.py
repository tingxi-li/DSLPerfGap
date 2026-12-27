"""Recreate the known oracle, multiset constraints and schedule independently of CUDA."""
from functools import lru_cache
from itertools import product

import numpy as np

from .bias_check import check_time
from .build import RESULTS
from .framework_check import signature,validate,validate_manifest
from .stats import data
from .tail_order_design import ARMS,ORDERS,PREP,PRS,check,digest,inputs,insertions,schedule,seed,winners


@lru_cache(maxsize=16)
def verify_inputs(m,n,r):
    q=inputs(m,n,r)
    truth={}
    high=None
    for name,values in q.items():
        assert name in ORDERS and values.shape==(m,n) and values.dtype==np.float32
        assert np.array_equal(np.sort(values,axis=-1),np.broadcast_to(np.arange(1,n+1),(m,n)))
        assert np.array_equal(values[:,-1024:],q["rise"][:,-1024:])
        assert np.array_equal(np.sort(values.reshape(m,-1,1024),axis=1),q["rise"].reshape(m,-1,1024))
        ids,v=winners(values,256)
        assert np.array_equal(np.take_along_axis(values,ids,axis=1),v)
        assert np.all(v==np.arange(n,n-256,-1))
        if high is None:
            high=ids,v
        else:
            assert np.array_equal(ids,high[0]) and np.array_equal(v,high[1])
        truth[name]=digest(values)
    assert len(set(truth.values()))==4
    return truth,*high


def verify_result(c,t,name):
    assert t["kind"]=="check" and t["stage"]==name
    assert set(t["versions"])==set(ORDERS)
    result=t["safe"]
    keys={"a"} if c["pr"]==10009 else {"a","y"}
    for group in t["versions"].values():
        assert set(group)==set(ARMS)
        for arm in group.values():
            assert set(arm["matches"])==keys
            result=result and all(arm["matches"].values()) and arm["intact"]
    assert result==t["valid"]
    return result


def job(p,r,folder,build):
    raw=data(folder/f"{p}-{r}.jsonl.gz")
    env,h=raw[:2]
    assert env["seed"]==seed(p,r) and h["kind"]=="panel" and h["builds"]==build
    assert (h["pr"],h["run"],h["smoke"])==(p,r,r==3)
    assert raw[-2]["kind"]=="complete"
    todo=iter(raw[2:-2])
    failures=[]
    order=schedule(p,r)
    for pos,c in enumerate(order):
        def take(kind):
            row=next(todo)
            assert row["kind"]==kind
            assert (row["pr"],row["run"],row["pos"],row["index"])==(p,r,pos,c["index"])
            return row
        q=take("case")
        assert c==q["params"]
        x,i,v=verify_inputs(c["m"],c["n"],r)
        assert q["hashes"]==dict(x=x,index=digest(i[:,:c["k"]]),values=digest(v[:,:c["k"]]))
        record=dict(**c,pos=pos,run=r,expected=q["hashes"]["index"],values=q["hashes"]["values"],**x)
        ready=verify_result(c,take("check"),"direct")
        samples={}
        if ready:
            setup=take("setup")
            ns=setup["nodes"]
            assert validate(c,ns)==setup["signatures"]
            record.update(setup=setup["setup"],parent=signature(ns["old"],True),
                          merge=signature(ns["new"],True),nodes=len(ns["new"]),old_nodes=len(ns["old"]))
            record["same"]=int(record["parent"]==record["merge"])
            if p==40941:
                a,=ns["old"]
                assert "KeMatrixTopK" in a["kernel"] and a["block"]==[256,1,1] and a["grid"]==[c["m"],1,1]
                for name in ORDERS:
                    record["insert_"+name]=insertions(c["n"],c["k"],name,r)
            ready=verify_result(c,take("check"),"captured")
            if ready and r!=3:
                for _ in PREP:
                    row=take("time")
                    phase=row["phase"]
                    assert phase not in samples
                    samples[phase]=check_time(row,[f"{v}_{a}" for v in ORDERS for a in ARMS],phase,PREP[phase],1,31)
                    ready=verify_result(c,take("check"),phase) and ready
        end=take("finish")
        assert end["valid"]==ready
        record.update(valid=int(ready),elapsed=end["elapsed"])
        if not ready:
            failures.append(c["index"])
        yield record,samples if ready else {}
    assert not list(todo) and raw[-2]["count"]==len(order) and raw[-2]["failures"]==failures


def batch(folder,smoke,root=RESULTS):
    check()
    build=validate_manifest(root)
    for r,p in product([3] if smoke else range(3),PRS):
        yield from job(p,r,folder,build)


if __name__=="__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",required=True,type=Path)
    args=parser.parse_args()
    logs=list(batch(args.smoke,True))
    print("ready",sum(t["valid"] for t,_ in logs),"of",len(logs))
