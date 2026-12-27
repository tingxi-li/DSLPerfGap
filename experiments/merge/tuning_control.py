"""Confirm configuration-dependent behavior at a byte-identical decoder."""
from argparse import ArgumentParser
import gc
from pathlib import Path

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import session,sync_time,telemetry
from .backend import Call,FILES as ORIGINAL,load,load_docs,metadata,model,node_summary,records
from .backend_call import evaluate
from .backend_design import BLOCKS,hashed
from .backend_fixed import choices,tuners
from .build import HERE,RESULTS
from .lm import capture
from .lm_inputs import signature
from .tuning_design import ARMS,MODELS,SCOPE,WARPS,decode,schedule,seed

FILES=(*ORIGINAL,"backend_fixed.py","TUNING_CONTROL.md","tuning_control.py","tuning_design.py")


class Config:
    def __init__(self):
        self.ops=tuners()
        self.menu={k:choices(v) for k,v in self.ops.items()}
        assert all(not t.cache for t in self.ops.values())

    def execute(self,obj,ph,arm):
        label,w=decode(arm)
        for k,op in self.ops.items():
            op.configs=[self.menu[k][w]]
        return getattr(obj,ph)(label)


def setup(run,q,ops,config):
    bank={}
    for ph in run.order(SCOPE):
        items={}
        for name in run.order(ARMS):
            f=lambda:config.execute(ops,ph,name)
            for _ in range(2):
                f()
            sync_time()
            fn,nodes=capture(f)
            y=fn()
            trace=node_summary(nodes)
            count=q["layers"] if ph=="full" else 1
            assert trace["calls"]==dict(paged=count,write=count,reduce=count)
            slot,=[z for z in trace["launch"] if z.startswith("paged/")]
            assert int(slot.split("/")[-2])==32*decode(name)[1]
            run.write("capture",phase=ph,arm=name,trace=trace)
            items[name]=(fn,y)
        bank[ph]=items
    return bank


def tracing(run,op,config,direct):
    original=op.one
    traces={}
    for label in ("old","new"):
        for w in WARPS:
            log=[]
            def tap(kind,i,q,k,v):
                assert kind==label and i==len(log)
                x=signature((q,k,v))
                result=original(kind,i,q,k,v)
                log.append([x,signature((result,))])
                return result
            op.one=tap
            name=label+str(w)
            try:
                op.poison(-3.)
                y=config.execute(op,"full",name)
                assert torch.equal(y,direct[name]) and len(log)==op.layers and op.prefix_ok()
            finally:
                op.one=original
            traces[name]=log
    run.write("layers",traces=traces)


def tests(run,op,ph,ref,bank,config,smoke):
    direct={}
    def memory_ok():
        assert all(torch.equal(op.linear[0,i,op.start:op.n],t) for i,t in enumerate(op.inputs[1:]))
        assert op.prefix_ok() and torch.isfinite(op.linear[:op.layers if ph=="full" else 1,:,op.start:op.n]).all()
    for a in run.order(ARMS):
        op.poison(-7 if a.startswith("aa") else 11)
        direct[a]=config.execute(op,ph,a)
        memory_ok()
    if ph=="full":
        tracing(run,op,config,direct)
    def prove(v):
        equality={}
        for arm in run.order(ARMS):
            fn,y=bank[arm]
            y.fill_(torch.nan)
            op.poison(v)
            fn()
            memory_ok()
            equality[arm]=torch.equal(y,direct[arm])
        return equality
    pre=prove(13)
    if smoke:
        for name in run.order(ARMS):
            bank[name][0]()
    else:
        run.bench({k:f for k,(f,y) in bank.items()},ph,blocks=BLOCKS[ph],warm=2)
    terminal={k:torch.equal(y,direct[k]) for k,(_,y) in bank.items()}
    post=prove(-11)
    for a,y in direct.items():
        w=decode(a)[1]
        base=direct["old"+str(w)]
        same=evaluate(y,base,ph)
        origin=evaluate(y,direct["old4"],ph)
        stock=evaluate(y,ref,ph)
        ok=pre[a] and terminal[a] and post[a] and same["exact"] and origin["valid"] and stock["valid"]
        run.write("check",phase=ph,arm=a,same=same,origin=origin,stock=stock,valid=ok,before=pre[a],
                  after=post[a],terminal=terminal[a],ref=signature((ref,)),out=signature((y,)))


def case(run,net,q,order,mods,docs,config,smoke):
    run.tags.update(index=q["index"],n=q["n"])
    run.write("case",params=q,order=order)
    op=Call(net,q,mods)
    for step,i in enumerate(order):
        doc,ids=docs[i]
        run.tags.update(request=i)
        op.assign(ids)
        full,local=op.observe()
        inputs=op.check_input()
        if step==0:
            graphs=setup(run,q,op,config)
        for ph in run.order(SCOPE):
            tests(run,op,ph,full if ph=="full" else local,graphs[ph],config,smoke)
        assert inputs==op.check_input()
        run.write("request",id=doc,document=hashed(ids),prefix=hashed(ids[:q["n"]]),inputs=inputs,
                  hw=telemetry(),allocated=torch.cuda.max_memory_allocated())
        del run.tags["request"]
        print(run.tags["model"],run.tags["run"],q["n"],i,flush=True)
    del run.tags["index"],run.tags["n"]


@torch.no_grad()
def main(k,r,folder,smoke):
    with session(folder/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/f for f in FILES]) as run:
        run.tags=dict(model=k,run=r)
        net=model(k,"fp16")
        mods=load()
        config=Config()
        docs=load_docs(k,r)
        todo=schedule(k,r)
        run.write("configuration",source=records(),net=metadata(net),corpus=HASHES["data.zip"],
                  smoke=smoke,warps=WARPS)
        for q,ix in todo:
            torch.cuda.empty_cache()
            case(run,net,q,ix if not smoke else [ix[0]],mods,docs,config,smoke)
            gc.collect()
        run.write("end",hw=telemetry())
        print("Complete",k,r,round(sync_time()-run.t0,2),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"tuning")
    args=cli.parse_args()
    assert not args.smoke or args.out.resolve()!=(RESULTS/"tuning").resolve()
    main(args.model,args.run,args.out,args.smoke)
