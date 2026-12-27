"""Time plans frozen from the isolated GPU run on complete pretrained classifiers."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry

from .bias_base import FILES,TYPES,prepare
from .bias_call import Monitor,forward,observe,reset
from .bias_check import plans
from .bias_design import (BLOCKS,batch_order,check,dtype_order,indices,
                          models,seed,sequence)
from . import bias_panels
from .bias_nodes import check_assignments,group
from .build import HERE,RESULTS
from .driver_graph import launches
from .lm_inputs import signature
from .vision_ops import pretrained

ROOT=RESULTS/"bias_full"
CODE=FILES+("BIAS_PANELS.md","bias_panels.py","bias_check.py","bias_full.py","bias_nodes.py","geometry_check.py","bias_local.py")


def direct(net,x,key,assign,ref,saved):
    reset(net,key)
    with Monitor(key,plan=assign,observe=True) as m:
        out=net(x)
    assert m.pos==len(assign)
    exact=all(torch.equal(lhs,rhs) for left,right in zip(m.actual,saved,strict=True)
              for lhs,rhs in zip(left,right,strict=True))
    return dict(sites=m.pos,exact=exact,final=torch.equal(out,ref))


def capture(fn):
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    out=fn()
    g.capture_end()
    g.instantiate()
    replay=g.replay
    return replay,out,group(launches(g))


def validate(run,stage,ref,ys):
    equal={a:torch.equal(y,ref) for a,y in ys.items()}
    matches={a:int((y.argmax(-1)==ref.argmax(-1)).sum()) for a,y in ys.items()}
    run.write("check",stage=stage,equal=equal,top=matches,reference=signature((ref,)))
    assert all(equal.values()) and min(matches.values())==ref.size(0)


def setting(run,net,key,r,dtype,b,pictures,local,chosen,smoke,panel):
    names=bias_panels.PANELS[panel]
    run.tags=dict(model=key,run=r,dtype=dtype,batch=b,panel=panel)
    start=sync_time()
    order=sequence(key,r,b,dtype)
    position=order[:1] if smoke else order
    xs={p:pictures[p][:b].to(device="cuda",dtype=TYPES[dtype]) for p in position}
    x=xs[position[0]].clone()
    ref,saved,hashes,warm=observe(net,x,key,verify_warm=True)
    assert hashes==[v["hashes"] for v in local]
    plan=chosen["plans"]
    run.write("setting",images=position,hashes=hashes,warm=warm,choice=chosen)
    graphs,ys,nodes={},{},{}
    for a in run.order(names):
        assignment=None if a=="native" else plan[a]
        fn=partial(forward,net,x,key,assignment)
        if a=="native":
            checked=dict(sites=len(saved),exact=True,final=torch.equal(fn(),ref))
        else:
            checked=direct(net,x,key,assignment,ref,saved)
        run.write("direct",arm=a,**checked)
        assert checked["exact"] and checked["final"]
        graphs[a],ys[a],nodes[a]=capture(fn)
        ys[a].fill_(torch.nan)
        graphs[a]()
        assert torch.equal(ys[a],ref)
        run.write("graph",arm=a,info=nodes[a])
    check_assignments(plan,nodes,[v["nodes"] for v in local])
    run.write("setup",elapsed=sync_time()-start)
    for p in position:
        run.tags["request"]=p
        x.copy_(xs[p])
        ref,_,new_hash,warm=observe(net,x,key,verify_warm=True)
        assert new_hash==hashes and bool(torch.isfinite(ref).all())
        run.write("input",ids=indices(r)[p][:b],image=signature((x,)),constant=new_hash==hashes,warm=warm)
        for a in run.order(names):
            ys[a].fill_(torch.nan)
            graphs[a]()
        validate(run,"before",ref,ys)
        if not smoke:
            run.bench(graphs,"full",blocks=BLOCKS)
        else:
            for a in run.order(names):
                graphs[a]()
        validate(run,"after",ref,ys)
        assert torch.equal(xs[p],x)
        run.tags.pop("request")
    run.write("finish",elapsed=sync_time()-start,allocated=torch.cuda.max_memory_allocated())
    run.tags={}
    print(key,r,dtype,b,panel,"requests",len(position),"warm",warm,"seconds",round(sync_time()-start,2),flush=True)


@torch.no_grad()
def main(key,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    check()
    link,chosen,local=plans(key)
    with session(folder/f"{key}-{r}.jsonl.gz",seed(key,r,"full"),[str(HERE/f) for f in CODE]) as run:
        bias_panels.check()
        xs=prepare(run,key,r,smoke)
        run.write("source",process_zero=link,choices=chosen)
        for dtype in dtype_order(key,r,"full"):
            net=pretrained(key).to(device="cuda",dtype=TYPES[dtype])
            for b in batch_order(key,r,dtype):
                for panel in bias_panels.sequence(key,r,b,dtype):
                    torch.cuda.reset_peak_memory_stats()
                    setting(run,net,key,r,dtype,b,xs,local[dtype],chosen[dtype],smoke,panel)
                    reset(net,key)
                    torch.cuda.empty_cache()
            del net
            torch.cuda.empty_cache()
        run.write("complete",settings=4,panels=8,hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=models(),required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    main(a.model,a.run,a.smoke,a.out)
