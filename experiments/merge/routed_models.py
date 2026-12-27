"""Real small-batch routing, per expert layer and over a full cached forward."""
import argparse
from functools import partial
import gc
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from experiments.pilot.common import compare,session,sync_time,telemetry
from .build import HERE,RESULTS
from .decode_step import Step,select
from .design import read
from .models import directory
from .moe_assets import KEYS,verify
from .moe_design import DIMS,boundary
from .moe_pair import paired
from .routing import reference,oracle,assignment

FILES=("routed_models.py","ROUTED_MODELS.md","moe_build.py","moe_design.py","moe_pair.py",
       "moe_assets.py","moe_weights.csv","models.py","routing.py","decode_step.py","locked.sh")


def inputs(model):
    yield 1,"distinct"
    for batch in range(2,boundary(model)+2):
        for variant in ("distinct","repeat","prefix"):
            yield batch,variant


def materialize(key,r,b,pattern,count=6):
    meta,data=select(key,r,b,count)
    if pattern!="distinct":
        for group in data:
            cols=slice(None) if pattern=="repeat" else slice(-1)
            group[:,cols]=group[0,cols].clone()
    return meta,data


class Routed(nn.Module):
    def __init__(self,block,width,d,experts):
        super().__init__()
        self.block=block
        self.path=None
        self.record=False
        self.copied=None
        self.w1=torch.empty((experts,2*d,width),device="cuda",dtype=torch.bfloat16)
        self.w2=torch.empty((experts,width,d),device="cuda",dtype=torch.bfloat16)
        assert len(block.experts)==experts and not block.norm_topk_prob
        for j,expert in enumerate(block.experts):
            for proj,target in ((expert.gate_proj,self.w1[j,:d]),(expert.up_proj,self.w1[j,d:]),
                                (expert.down_proj,self.w2[j])):
                assert proj.bias is None and target.shape==proj.weight.shape and proj.weight.dtype==target.dtype
                target.copy_(proj.weight)
                # The stock module and fused path see the exact same weights.
                proj.weight=nn.Parameter(target,requires_grad=False)
                assert proj.weight.data_ptr()==target.data_ptr()

    def forward(self,states):
        if self.path is None:
            return self.block(states)
        shape=states.shape
        x=states.view(-1,shape[-1])
        logits=self.block.gate(x)
        weight,idx=torch.softmax(logits,dim=1,dtype=torch.float32).topk(self.block.top_k,dim=-1)
        ids=idx.int().contiguous()
        score=weight.to(x.dtype).float().contiguous()
        if self.record:
            self.copied=(x.clone(),score.clone(),ids.clone())
        out=self.path(x,self.w1,self.w2,score,ids)
        if hasattr(self.block,"shared_expert"):
            shared=self.block.shared_expert(x)
            gate=torch.sigmoid(self.block.shared_expert_gate(x))
            out=out+gate*shared
        return out.reshape(shape),logits


class Stack:
    def __init__(self,key,pr):
        self.key=key
        self.net=AutoModelForCausalLM.from_pretrained(directory(key),local_files_only=True,
                   torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval()
        cfg=self.net.config
        e,k,h,n,_,_=DIMS[key]
        assert cfg.hidden_act=="silu" and cfg.num_experts==e and cfg.num_experts_per_tok==k
        assert cfg.hidden_size==h and cfg.num_hidden_layers=={"qwenmoe":24,"olmoe":16}[key]
        self.blocks=[]
        for layer in self.net.model.layers:
            layer.mlp=Routed(layer.mlp,h,n,e)
            self.blocks.append(layer.mlp)
        self.net.cuda().eval()
        self.paths={}
        old,new=paired(pr)
        self.paths.update(old=old,new=new,direct=new.force("direct"),grouped=new.force("grouped"))
        self.choose("old")

    def choose(self,arm):
        if arm=="stock":
            for layer in self.blocks:
                layer.path=None
            return
        n=len(self.blocks)
        boundary_={"first":1,"quarter":n//4,"half":n//2,"all":n}.get(arm,0)
        base=self.paths[arm] if arm in ("direct","grouped") else self.paths["old"]
        for i,layer in enumerate(self.blocks):
            layer.path=self.paths["new"] if i<boundary_ else base

    def forward(self,arm,step):
        self.choose(arm)
        return step()

    def trace(self,step):
        self.choose("old")
        for layer in self.blocks:
            layer.record=True
        step.poison()
        baseline=step()
        tensors=[]
        for layer in self.blocks:
            layer.record=False
            assert layer.copied is not None
            tensors.append(layer.copied)
            layer.copied=None
        return baseline,tensors


def local(run,stack,replays):
    for i in run.order(range(len(stack.blocks))):
        layer=stack.blocks[i]
        x,w,ids=slots=tuple(t.clone() for t in replays[0][i])
        args=(x,layer.w1,layer.w2,w,ids)
        funcs={a:partial(stack.paths[a if a!="aa" else "old"],*args) for a in ("old","new","aa")}
        run.tags.update(layer=i)
        graphs=run.capture(funcs,"experts")
        for j,rows in enumerate(replays):
            for t,f in zip(slots,rows[i],strict=True):
                t.copy_(f)
            ref=reference(*args)
            trace={}
            for arm in ("old","new"):
                with stack.paths[arm].traced() as log:
                    tmp=funcs[arm]()
                path="direct" if arm=="new" and len(ids)<=boundary(stack.key) else "grouped"
                assignment(ids,log,path)
                trace[arm]=log
            run.write("trace",request=j,ids=ids.tolist(),active=ids.unique().numel(),trace=trace)
            for fn,_ in graphs.values():
                fn()
            anchor=graphs["old"][1]
            for arm,(_,out) in graphs.items():
                p=compare(out,anchor)
                g=oracle(out,ref)
                run.write("check",phase="experts",request=j,arm=arm,
                          passed=p["exact"] and g["passed"],pair=p,reference=g)
            for prep in run.order(("evict","repeat")):
                run.bench({a:g[0] for a,g in graphs.items()},"experts",prep=prep,blocks=31,request=j)
        del graphs
    run.tags.pop("layer")


def agreement(a,b):
    c=compare(a,b)
    c.update(predictions=a.shape[0],same_top1=int((a.argmax(-1)==b.argmax(-1)).sum().item()))
    return c


def wall(run,stack,step,graphs,j):
    arms=("old","aa","all")
    order=[run.order(arms) for _ in range(7)]
    values={a:[] for a in arms}
    ok={a:True for a in arms}
    for names in order:
        for a in names:
            stack.choose(a)
            step.poison()
            t=sync_time()
            y=step()
            values[a].append((sync_time()-t)*1e6)
            ok[a]&=torch.equal(y,graphs[a][1])
    run.write("wall",phase="eager",request=j,samples=values,order=order,agreement=ok,hw=telemetry())


def measure(run,stack,requests):
    stack.choose("old")
    step=Step(stack.net,requests[0])
    arms=("old","aa","first","quarter","half","all","grouped","direct")
    graphs=run.capture({a:partial(stack.forward,a,step) for a in arms},"full")
    replays=[]
    for j,tokens in enumerate(requests):
        stack.choose("old")
        dynamic=step.update(tokens)
        anchor,values=stack.trace(step)
        replays.append(values)
        step.poison()
        stock=stack.forward("stock",step)
        run.write("baseline",request=j,stock=agreement(anchor,stock),dynamic=agreement(anchor,dynamic),
                  count_unique_last=int(tokens[:,-1].unique().numel()))
        for arm,(fn,y) in graphs.items():
            step.poison()
            fn()
            p=agreement(y,anchor)
            g=agreement(y,stock)
            run.write("check",phase="full",request=j,arm=arm,passed=p["exact"] and p["finite"],
                      pair=p,reference=g)
        run.bench({a:g[0] for a,g in graphs.items()},"full",blocks=11,request=j)
        if tokens.size(0)==boundary(stack.key) and run.tags["pattern"] in ("distinct","repeat"):
            wall(run,stack,step,graphs,j)
    del graphs
    local(run,stack,replays)


@torch.inference_mode()
def main(args):
    model=args.model
    path=args.out/f"{args.pr}-{model}-{args.run}.jsonl.gz"
    seed=5512899+args.run*230000+args.pr+13000*int(model=="olmoe")
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        info=verify(model)
        build,=[r for r in read(RESULTS/"moe_builds.csv") if int(r["pr"])==args.pr]
        run.write("configuration",manifest=info,build=build,smoke=args.smoke)
        stack=Stack(model,args.pr)
        print("model",model,"allocated",torch.cuda.memory_allocated(),flush=True)
        for b,pattern in run.order(list(inputs(model))):
            if args.smoke and (b!=boundary(model) or pattern!="distinct"):
                continue
            meta,requests=materialize(model,args.run,b,pattern,count=1 if args.smoke else 6)
            run.tags=dict(model=model,pattern=pattern,batch=b,run=args.run,pr=args.pr)
            run.write("inputs",metadata=meta,hw=telemetry())
            measure(run,stack,requests)
            print("complete",run.tags,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--model",required=True,choices=KEYS)
    p.add_argument("--pr",required=True,type=int,choices=(29354,39016))
    p.add_argument("--out",type=Path,default=RESULTS/"routed_models")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
