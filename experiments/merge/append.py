"""Test two public paged cache optimizations including metadata reuse."""
import argparse
from functools import partial
import gc
import itertools
from pathlib import Path

import torch
import triton

from experiments.pilot.common import session, telemetry
from .append_build import load, convert
from .append_design import generate, stack
from .build import HERE, RESULTS
from .design import read
from .graph_nodes import node_types

FILES=("append.py","append_design.py","append_public.csv","append_build.py","APPEND.md",
       "graph_nodes.py","fi_build.py","locked.sh")


def index(values):
    return torch.tensor(values,device="cuda",dtype=torch.int32)


class Write:
    def __init__(self, row, versions, helpers):
        self.row=row
        self.old,self.new=versions
        self.aux=helpers
        self.mla=row["pr"]==3524
        self.page=p=row["page"]
        self.depth=l=row["depth"]
        self.n=n=row["nnz"]
        q=row["append"]
        h,d=row["heads"],row["width"]
        start=row["prefix"]
        total=[start+t for t in q]
        sizes=[(t+p-1)//p for t in total]
        np=sum(sizes)
        self.ptr=index(list(itertools.accumulate(q,initial=0)))
        self.table=index(list(itertools.accumulate(sizes,initial=0)))
        self.last=index([(t-1)%p+1 for t in total])
        device=torch.device("cuda")
        order=torch.randperm if start else torch.arange
        self.mapping=order(np,dtype=torch.int32,device=device)
        self.seq=index(total)
        time=torch.arange(n,dtype=torch.int32,device=device)
        batch=torch.arange(len(q),dtype=torch.int32,device=device).repeat_interleave(index(q),output_size=n)
        pos=time-self.ptr[batch]+start
        self.batch,self.pos=batch,pos
        pages=self.mapping[self.table[batch]+pos//p].long()
        slots=(pos%p).long()
        self.valid=True
        if self.mla:
            assert l==1 and h==1
            dt=torch.bfloat16
            self.inputs=[torch.rand(n,w,dtype=dt,device=device) for w in (512,64)]
            self.buffers=[torch.empty(np+1,p,w,dtype=dt,device=device) for w in (512,64)]
            self.refs=[torch.full_like(x,-1) for x in self.buffers]
            for expected,val in zip(self.refs,self.inputs):
                expected[pages,slots]=val
            self.params=[(*self.inputs,batch,pos,*self.buffers,self.mapping,self.table,self.last)]
        else:
            cap=np+1 if l>1 else 256000//p
            assert cap>np
            dt=torch.float16
            self.inputs=[torch.rand(l,n,h,d,dtype=dt,device=device) for _ in range(2)]
            self.buffers=[torch.empty(l,cap,2,p,h,d,dtype=dt,device=device)]
            self.refs=[torch.full_like(x,-1) for x in self.buffers]
            for j,val in enumerate(self.inputs):
                self.refs[0][:,:,j][:,pages,slots]=val
            self.params=[(self.inputs[0][i],self.inputs[1][i],self.buffers[0][i,:,0],
                          self.buffers[0][i,:,1],self.mapping,self.table,self.last,0) for i in range(l)]
            self.batch,self.pos=self.compute(True)
            self.valid=(torch.equal(batch,self.batch) and torch.equal(pos,self.pos) and
                        torch.equal(self.seq,self.aux.get_seq_lens(self.table,self.last,p)))
        self.elements=sum(t.numel() for t in self.buffers)
        self.bytes=sum(t.numel()*t.element_size() for t in self.inputs)

    def compute(self,full):
        seq=self.aux.get_seq_lens(self.table,self.last,self.page) if full else self.seq
        return self.aux.get_batch_indices_positions(self.ptr,seq,self.n)

    def invoke(self, arm):
        if self.mla:
            (self.old if arm in ("aa","old") else self.new)(*self.params[0])
        elif arm in ("old","aa"):
            for k,v,*rest in self.params:
                self.old(k,v,self.ptr,*rest)
        else:
            if arm=="ready":
                batch,pos=self.batch,self.pos
            elif arm in ("shared","known"):
                batch,pos=self.compute(arm=="shared")
            else:
                assert arm=="per_layer" and self.depth>1
            for k,v,*rest in self.params:
                if arm=="per_layer":
                    batch,pos=self.compute(True)
                self.new(k,v,batch,pos,*rest)

    def check(self,fn):
        for t in self.buffers:
            t.fill_(-1)
        fn()
        return all(torch.equal(actual,expected) for actual,expected in zip(self.buffers,self.refs))


def point(run, versions, helpers, row):
    test=Write(row,versions,helpers)
    arms=["old","ready"]
    if helpers:
        arms.extend(["known","shared"])
        if test.depth>1:
            arms.append("per_layer")
    actions={name:partial(test.invoke,name) for name in (*arms,"aa")}
    order=run.order(arms)
    timers,nodes,checks={},{},{}
    for name in order:
        fn=actions[name]
        checks[name+"_api"]=test.check(fn)
        if test.depth==1:
            timers[name]=1000*triton.testing.do_bench(fn)
        nodes[name]=node_types(fn)
        checks[name+"_post"]=test.check(fn)
    graphs=run.capture(actions,"cache")
    for name,(fn,_) in graphs.items():
        checks[name+"_graph"]=test.check(fn)
    valid=test.valid and all(checks.values())
    run.write("check",params=row,checks=checks,conversion=test.valid,valid=valid,kinds=nodes,
              api=timers,order=order,checked_elements=test.elements,payload_bytes=test.bytes,hw=telemetry())
    methods=[("graph","evict"),("graph","repeat")]
    if test.depth==1:
        methods.append(("direct","evict"))
    for kind,prep in run.order(methods):
        funcs=actions if kind=="direct" else {k:g[0] for k,g in graphs.items()}
        run.bench(funcs,kind,blocks=31,prep=prep,valid=valid)
    run.write("after",valid=all(test.check(g[0]) for g in graphs.values()),hw=telemetry())


@torch.inference_mode()
def main(args):
    pr=588 if args.which=="stack" else int(args.which)
    path=args.out/f"{args.which}-{args.run}.jsonl.gz"
    cases=list(stack() if args.which=="stack" else generate(pr))
    if args.smoke:
        select={"stack":(0,16,19),"588":(0,1,18),"3524":(0,4,16)}
        cases=[c for c in cases if c["index"] in select[args.which]]
    seed=7720111+args.run*381000+pr+int(args.which=="stack")*18000
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        versions=[load(pr,k) for k in ("old","new")]
        helpers=convert() if pr==588 else None
        builds=[r for r in read(RESULTS/"append_builds.csv") if int(r["pr"])==pr]
        run.write("configuration",pr=pr,run=args.run,which=args.which,smoke=args.smoke,builds=builds)
        for row in run.order(cases):
            run.tags=dict(run=args.run,pr=pr,index=row["index"],depth=row["depth"])
            point(run,versions,helpers,row)
            print("done",run.tags,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=int,choices=(0,1,2))
    p.add_argument("--which",required=True,choices=("588","3524","stack"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"append")
    main(p.parse_args())
