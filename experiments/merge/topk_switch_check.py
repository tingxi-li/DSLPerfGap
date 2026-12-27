"""Audit selected compiled kernels, graph arguments, fixed inputs and timed blocks."""
from argparse import ArgumentParser
from pathlib import Path

from .bias_check import check_time
from .build import RESULTS
from .framework_check import validate_manifest
from .stats import data
from .tail_order_check import verify_inputs
from .tail_order_design import digest
from .topk_switch_design import (PT,ARMS,ORDERS,PREP,SPECIAL,check_paths,plan,
                                 schedule,seed,valid_node)


def valid(t,stage):
    assert t["stage"]==stage and set(t["versions"])==set(ORDERS)
    good=bool(t["safe"])
    for block in t["versions"].values():
        assert set(block)==set(ARMS)
        for item in block.values():
            assert set(item["matches"])=={"y","a"}
            good=good and item["intact"] and all(item["matches"].values())
    assert t["valid"]==good
    return good


def job(r,folder,builds):
    raw=data(folder/f"{PT}-{r}.jsonl.gz")
    env,h,donors=raw[:3]
    assert env["seed"]==seed(r)
    assert h["kind"]=="panel" and (h["pr"],h["run"],h["smoke"])==(PT,r,r==3)
    assert h["builds"]==builds
    assert donors["kind"]=="donors" and set(donors["nodes"])==set(SPECIAL) and donors["unique"]
    for a,dim in SPECIAL.items():
        valid_node(donors["nodes"][a],*dim)
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==48
    events=iter(raw[3:-2])
    failures=[]
    for pos,c in enumerate(schedule(r)):
        def read(kind):
            t=next(events)
            assert t["kind"]==kind
            assert (t["index"],t["pos"],t["pr"],t["run"])==(c["index"],pos,PT,r)
            return t
        h=read("case")
        assert h["params"]==c
        original,idx,val=verify_inputs(1,c["n"],r+40)
        k=c["k"]
        assert h["hashes"]==dict(x=original,index=digest(idx[:,:k]),values=digest(val[:,:k]))
        t=read("setup")
        check_paths(c,t["nodes"])
        assert t["identical_arguments"] and t["matched"] and t["elapsed"]>0
        assert all(donors["nodes"][a]==t["nodes"][a] for a in SPECIAL)
        ok=valid(read("check"),"direct")
        ok=valid(read("check"),"captured") and ok
        samples={}
        if r!=3 and ok:
            for _ in PREP:
                clock=read("time")
                m=clock["phase"]
                assert m not in samples
                samples[m]=check_time(clock,[f"{v}_{a}" for v in ORDERS for a in ARMS],m,PREP[m],1,31)
                ok=valid(read("check"),m) and ok
        end=read("finish")
        assert end["valid"]==ok
        if not ok:
            failures.append(c["index"])
        item=dict(**c,**plan(c),run=r,pos=pos,valid=int(ok),elapsed=end["elapsed"],setup=t["elapsed"],
                  rise=original["rise"],fall=original["fall"],expected=h["hashes"]["index"],scores=h["hashes"]["values"])
        yield item,samples if ok else {}
    assert not list(events) and raw[-2]["failures"]==failures


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--run",default=3,type=int)
    opts=p.parse_args()
    cases=[x["valid"] for x,m in job(opts.run,opts.folder,validate_manifest(RESULTS))]
    print("valid",sum(cases),"of",len(cases))
    assert sum(cases)==len(cases)==48
