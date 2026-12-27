"""Diagnostic after the strict off-path equality failure, independent of the time samples."""
import argparse
from pathlib import Path

import torch

from experiments.pilot.common import session,telemetry
from .backend import Call,collect,evaluate,load,load_docs,model,signature
from .backend_design import FULL,grid,request_order,seed
from .build import HERE


def compare(y,anchor):
    return dict(**evaluate(y,anchor,"full"),signature=signature((y,)),
                different=(y!=anchor).sum().item(),address=y.data_ptr()%4096)


@torch.no_grad()
def main(path):
    k="qwen"
    r=0
    with session(path,seed(k,r),[HERE/f for f in ("backend_probe.py","backend.py","backend_call.py")]) as run:
        net=model(k,"fp16")
        bank=load()
        items=load_docs(k,r)
        q,=[t for t in grid(k) if t["index"]==16]
        assert q["pr"]==3465 and not q["active"] and q["n"]==1024
        obj=Call(net,q,bank)
        run.write("focus",params=q)
        for num,i in enumerate(request_order(k,r,1024,1)):
            doc,ids=items[i]
            obj.assign(ids)
            orig,_=obj.observe()
            if not num:
                graphs,outputs=collect(run,obj)
            run.tags.update(request=i)
            for rep in range(4):
                actual={}
                for arm in run.order(FULL):
                    obj.poison(-7 if arm=="aa" else 11)
                    actual[arm]=obj.full(arm)
                    assert arm=="stock" or obj.prefix_ok()
                for arm in run.order(FULL):
                    obj.poison(-19 if rep%2 else 23)
                    graphs["full"][arm]()
                out=outputs["full"]
                status={}
                for a in FULL:
                    status[a]={"direct":compare(actual[a],actual["old"]),
                               "replay":compare(out[a],out["old"]),
                               "both":compare(out[a],actual[a]),"reference":compare(out[a],orig)}
                bad={k:(s["direct"]["different"],s["replay"]["different"],s["both"]["different"]) for k,s in
                     status.items() if k!="stock" and any(not s[y]["exact"] for y in ("direct","replay","both"))}
                run.write("diagnosis",rep=rep,quality=status,hw=telemetry())
                print(i,rep,bad,flush=True)
            observed={}
            one=obj.one
            def trap(kind,layer,q,k,v):
                source=signature((q,k,v))
                y=one(kind,layer,q,k,v)
                registry.append((source,signature((y,)),q.data_ptr()%4096,y.data_ptr()%4096))
                return y
            obj.one=trap
            try:
                for arm in (*FULL,"old","new"):
                    if arm=="stock":
                        continue
                    registry=[]
                    obj.poison(11)
                    y=obj.full(arm)
                    assert len(registry)==q["layers"]
                    observed.setdefault(arm,[]).append((registry,signature((y,))))
            finally:
                obj.one=one
            run.write("layers",results=observed)
            print("layers",i,len(set(str(z[0][1]) for z in observed.values())),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    main(p.parse_args().path)
