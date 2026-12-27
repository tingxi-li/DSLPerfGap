"""Fixed code, shape and values, varying expert assignments from real traces."""
import argparse
from functools import partial
import hashlib
from pathlib import Path

import torch

from experiments.pilot.common import session,telemetry,sync_time,compare
from .build import HERE,RESULTS
from .design import read
from .moe_pair import paired
from .routing import oracle,reference,assignment
from .trace_assets import FAMILIES,verify
from .trace_design import trace,SHAPES,CONTEXT,SELECTED

FILES=("TRACE.md","trace_assets.py","trace_sources.csv","trace_workload.py",SELECTED,"trace_design.py",
       "moe_pair.py","moe_build.py","moe_route_build.py","ROUTING.md","routing.py","locked.sh")


def matrices(shape):
    e,k,h,n,tp,l=shape
    def make(*dims):
        return torch.randn(*dims,device="cuda",dtype=torch.bfloat16).mul_(dims[-1]**-.5)
    return make(e,2*n,h),make(e,h,n)


def collect(key,fold):
    e,k,h,n,tp,l=SHAPES[key]
    m=e//(4*k)
    data,layers=trace(key,fold)
    batch=[]
    for request,(ids,take) in enumerate(data):
        choices={s:torch.from_numpy(a.astype("int32")).cuda() for s,a in take.items()}
        choices["iid"]=torch.randn(m,l,e,device="cuda").topk(k).indices.int().contiguous()
        x=torch.randn(m,h,device="cuda",dtype=torch.bfloat16)
        score=torch.randn(m,k,device="cuda").softmax(1)
        batch.append((x,score,choices))
    return batch,layers


@torch.inference_mode()
def main(args):
    key=args.model
    e,k,h,n,tp,count=SHAPES[key]
    m=e//(4*k)
    seed=2317084+args.run*105001+FAMILIES.index(key)*4097
    path=args.out/f"{key}-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        run.tags=dict(model=key,pr=29354,run=args.run,batch=m)
        files=verify(key)
        batch,layers=collect(key,args.run)
        if args.smoke:
            batch=batch[:2]
        assert len(layers)==count
        builds=[r for r in read(RESULTS/"moe_builds.csv") if r["pr"]=="29354"]
        run.write("configuration",smoke=args.smoke,inputs=files,builds=builds,shape=SHAPES[key],layers=layers)
        old,new=paired(29354)
        w1,w2=matrices(SHAPES[key])
        x=batch[0][0].clone()
        score=batch[0][1].clone()
        ids=batch[0][2]["iid"][:,0].contiguous().clone()
        inputs=(x,w1,w2,score,ids)
        funcs={a:partial(fn,*inputs) for a,fn in (("aa",old),("old",old),("new",new))}
        probes={}
        for arm,kernel in (("old",old),("new",new)):
            with kernel.traced() as log:
                funcs[arm]()
            assignment(ids,log,"direct" if arm=="new" else "grouped")
            probes[arm]=log
        run.write("assignment",traces=probes)
        capture=run.capture(funcs,"experts")
        replays={a:g[0] for a,g in capture.items()}
        points=[(s,i) for s in CONTEXT for i in range(2 if args.smoke else count)]
        for j,(real,weights,choices) in enumerate(batch):
            x.copy_(real)
            score.copy_(weights)
            for s,i in run.order(points):
                run.tags.update(pattern=s,layer=layers[i],request=j)
                t=sync_time()
                ids.copy_(choices[s][:,i,:])
                unique=ids.unique().numel()
                assert 0<unique<=m*k
                checksum=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
                ref=reference(*inputs)
                for fn in replays.values():
                    fn()
                anchor=capture["old"][1]
                for arm,(_,out) in capture.items():
                    p=compare(out,anchor)
                    g=oracle(out,ref)
                    run.write("check",phase="experts",arm=arm,passed=p["exact"] and g["passed"],
                              pair=p,reference=g)
                run.write("trace",active=unique,ids=checksum,check_s=sync_time()-t,hw=telemetry())
                for prep in run.order(("evict","repeat")):
                    run.bench(replays,"experts",blocks=31,prep=prep)
            print("complete",key,j,flush=True)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--model",required=True,choices=FAMILIES)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"trace_workload")
    main(p.parse_args())
