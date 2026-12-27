"""Paired MoE controls and stable-input audit of the reported before/after table."""
import argparse
from collections import Counter
from functools import partial
import gc
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.pilot.common import session, telemetry, compare
from .build import HERE, RESULTS
from .design import read
from .graph_nodes import node_types
from .moe_design import DIMS, boundary, patterns, public, shapes
from .moe_pair import paired, router

FILES=("moe_design.py","moe_pair.py","moe_build.py","moe_route_build.py",
       "ROUTING.md","routing.py","graph_nodes.py","locked.sh")


def weights(key,scale):
    e,_,h,n,_,_=DIMS[key]
    def matrix(*dims):
        z=torch.randn(*dims,dtype=torch.bfloat16,device="cuda")
        return z.mul_(dims[-1]**-.5) if scale else z
    return matrix(e,2*n,h),matrix(e,h,n)


def tie(w1,w2,order,k):
    for tensor in (w1,w2):
        src=tensor.index_select(0,order[:k])
        for i in range(k,len(order),k):
            tensor.index_copy_(0,order[i:i+k],src[:len(order[i:i+k])])


def reference(x,w1,w2,score,ids):
    # At most 96 * 8 BF16 projections. Materialize only one expert in FP32
    # at a time. No shared computation with a vLLM implementation.
    target=x.new_empty((*ids.shape,x.shape[-1]),dtype=torch.float32)
    for i in ids.unique().tolist():
        token,j=torch.where(ids==i)
        u,v=F.linear(x[token].float(),w1[i].float()).chunk(2,dim=1)
        target[token,j]=F.linear(F.silu(u)*v,w2[i].float())
    return (target*score.unsqueeze(-1)).sum(1)


def oracle(y,ref):
    c=compare(y.float(),ref)
    c["passed"]=y.dtype==torch.bfloat16 and c["finite"] and c["rel_l2"]<=.02
    return c


def assignment(ids,record,expected):
    hist=Counter(ids.reshape(-1).tolist())
    assert len(record)==2 and record[0]["m_tile"]==record[1]["m_tile"]
    for r in record:
        tile=r["m_tile"]
        blocks=sum((v+tile-1)//tile for v in hist.values()) if expected=="grouped" else ids.numel()
        assert r["assignment"]==expected and r["padded"]==blocks*tile,(expected,r,hist)


def same(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)


def controls(run,calls,key,m,w1,w2,tied):
    e,k,h,n,_,_=DIMS[key]
    x=torch.randn(m,h,dtype=torch.bfloat16,device="cuda")
    score=torch.randn(m,k,device="cuda").softmax(-1)
    order=torch.randperm(e,device="cuda")
    if tied:
        tie(w1,w2,order,k)
    anchor=None
    for p in run.order(patterns(key,m,tied)):
        if not p:
            ids=torch.randn(m,e,device=x.device).topk(k).indices
        else:
            ids=order[:p*k].view(p,k)[torch.arange(m,device=x.device)%p]
        ids=ids.int().contiguous()
        uid=ids.unique().numel()
        assert not p or uid==p*k
        run.tags.update(key=key,m=m,tied=tied,p=p,active=uid)
        args=(x,w1,w2,score,ids)
        ref=reference(*args)
        checks,counts,traces={},{},{}
        values={}
        for name in run.order(calls):
            kernel=calls[name]
            with kernel.traced() as log:
                values[name]=kernel(*args)
            expected={"old":"grouped","new":"direct" if m<=boundary(key) else "grouped"}.get(name,name)
            assignment(ids,log,expected)
            traces[name]=log
            checks[name]=oracle(values[name],ref)
            counts[name]=node_types(partial(kernel,*args))
        funcs={name:partial(call,*args) for name,call in calls.items()}
        funcs["aa"]=funcs["old"]
        graphs=run.capture(funcs,"experts")
        exact={name:same(y,values["old"]) for name,y in values.items()}
        for name,(fn,y) in graphs.items():
            fn()
            exact["replay_"+name]=same(y,values["old"])
        if tied:
            if anchor is None:
                anchor=values["old"].clone()
            exact["tied"]=same(values["old"],anchor)
        ok=all(exact.values()) and all(c["passed"] for c in checks.values())
        run.write("check",valid=ok,checks=checks,exact=exact,kinds=counts,traces=traces,
                  ids=ids.tolist(),hw=telemetry())
        for prep in run.order(("evict","repeat")):
            run.bench({a:f for a,(f,_) in graphs.items()},"experts",blocks=31,prep=prep,valid=ok)
        run.write("after",valid=all(same(y,values["old"]) for _,y in graphs.values()))
        print("done",run.tags,ok,flush=True)


def inplace_trace(kernel,route,x,logits,w1,w2,k):
    cur=x.clone()
    out=[]
    finite=[]
    weights,ids,_=route(cur,logits,k,True)
    for _ in range(10):
        y=kernel.ns["fused_experts_impl"](cur,w1,w2,weights,ids,inplace=True)
        assert y.data_ptr()==cur.data_ptr()
        out.append(y.float().abs().amax().item())
        finite.append(math.isfinite(out[-1]))
    return dict(finite=finite,amplitude=[a if good else None for a,good in zip(out,finite)])


def benchmark(run,old,new,route,key,m,w1,w2):
    e,k,h,n,_,_=DIMS[key]
    x=torch.randn(m,h,dtype=w1.dtype,device="cuda")
    gates=torch.randn(100,m,e,dtype=torch.float32,device="cuda")
    slot=gates[0].clone()
    run.tags.update(key=key,m=m)
    inplace={a:inplace_trace(kernel,route,x,slot,w1,w2,k) for a,kernel in (("old",old),("new",new))}
    run.write("inplace_check",traces=inplace)
    score,ids,_=route(x,slot,k,True)
    ref=reference(x,w1,w2,score,ids)
    checks={}
    traces={}
    for name,kernel in (("old",old),("new",new)):
        with kernel.traced() as log:
            y=kernel(x,w1,w2,score,ids)
        assignment(ids,log,"direct" if name=="new" and m<=boundary(key) else "grouped")
        checks[name]=oracle(y,ref)
        traces[name]=log

    def repeat(kernel):
        for _ in range(10):
            score,ids,_=route(x,slot,k,True)
            y=kernel(x,w1,w2,score,ids)
        return y,score,ids
    graphs=run.capture({"old":partial(repeat,old),"new":partial(repeat,new),
                        "aa":partial(repeat,old)},"developer")
    for _ in range(5):
        for fn,_ in graphs.values():
            fn()
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    samples={a:[] for a in graphs}
    exact=[]
    id_valid=[]
    order=[]
    base=x.clone()
    for logits in gates:
        slot.copy_(logits)
        torch.cuda.synchronize()
        order.append(run.order(graphs))
        for name in order[-1]:
            fn,_=graphs[name]
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end)*1000/10)
        y,score,ids=graphs["old"][1]
        exact.append(all(same(a,b) for _,outs in graphs.values()
                         for a,b in zip((y,score,ids),outs)) and bool(torch.isfinite(y).all()))
        prob=logits.softmax(-1)
        choice=prob.gather(1,ids.long())
        ordered=ids.sort().values
        id_valid.append(bool(torch.all(ordered[:,1:]!=ordered[:,:-1]))
                        and torch.allclose(choice,prob.topk(k).values,atol=1e-5,rtol=1e-5)
                        and torch.allclose(score,choice/choice.sum(-1,keepdim=True),atol=1e-5,rtol=1e-5))
    ok=all(exact) and all(id_valid) and same(x,base) and all(x["passed"] for x in checks.values())
    run.write("time",phase="developer",valid=ok,checks=checks,traces=traces,inner=10,
              exact=exact,id_valid=id_valid,constant=same(x,base),order=order,samples=samples,hw=telemetry())
    print("timer",key,m,ok,flush=True)


@torch.inference_mode()
def main(args):
    public_grid=args.which=="dev"
    pr=29354 if public_grid else int(args.which)
    name=f"{args.which}-{args.run}.jsonl.gz"
    seed=1175434+100001*args.run+pr+int(public_grid)*300000
    with session(args.out/name,seed,[str(HERE/f) for f in FILES]) as run:
        run.tags=dict(pr=pr,run=args.run)
        builds=[x for x in read(RESULTS/"moe_builds.csv") if int(x["pr"])==pr]
        run.write("configuration",builds=builds,smoke=args.smoke,dims=DIMS,
                  route=read(RESULTS/"moe_topk_build.csv") if public_grid else None)
        old,new=paired(pr)
        if public_grid:
            route=router()
            keys=[name for name,params in DIMS.items() if params[-1]]
        else:
            calls={"old":old,"new":new,"direct":new.force("direct"),"grouped":new.force("grouped")}
            keys=list(DIMS)
        for key in run.order(keys):
            if args.smoke and key not in ("maverick","gptoss"):
                continue
            w1,w2=weights(key,not public_grid)
            if public_grid:
                for m in run.order(DIMS[key][-1]):
                    if not args.smoke or m in (1,8):
                        benchmark(run,old,new,route,key,m,w1,w2)
            else:
                for m in run.order(shapes(key)):
                    if not args.smoke or m==boundary(key):
                        controls(run,calls,key,m,w1,w2,0)
                # Once weights are tied, subsequent ordinary tests would change.
                controls(run,calls,key,boundary(key),w1,w2,1)
            del w1,w2
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--which",required=True,choices=("dev","29354","39016"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"routing")
    main(p.parse_args())
