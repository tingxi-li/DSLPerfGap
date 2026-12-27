"""Untangle extra producer grid programs and the width of the split reduction."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType
import gc
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .backend import (Call,cache_hash,evaluate,hashed,load,load_docs,metadata,model,node_summary,
                      records,signature,FILES as BACKEND)
from .build import HERE,RESULTS
from .chain_driver import chain
from .decode_split_design import (BLOCKS,FAMILY,MODELS,NORMAL,PAGE,REPEATS,schedule,seed,setting,
                                  variants)
from .driver_graph import launches

FILES=(*BACKEND,"DECODE_SPLIT.md","decode_split.py","decode_split_design.py","chain_driver.py")
PRIMARY=("old","undo","s8","s16","s32","new")


class Launch:
    """Log the exact Triton arguments passed by the historical Python function."""
    def __init__(self,op):
        self.op=op
        self.called=0

    def __getitem__(self,grid):
        self.grid=grid
        def submit(*args,**kw):
            self.args=args
            self.kw=kw
            self.called+=1
            return self.op[grid](*args,**kw)
        return submit


class Parts:
    def __init__(self,obj,arm):
        p=setting(obj.n,arm)
        self.arm=arm
        self.n=obj.n
        source="old" if arm=="old" else "new"
        impl=obj.ops[source]
        op=impl.paged_attention_fwd
        env=op.__globals__.copy()
        if arm not in ("old","new"):
            assert "_get_split_k" in env
            env["_get_split_k"]=lambda device,heads,batch:p["s"]
        a="_fwd_grouped_split_kernel"
        b="_reduce_split_kernel"
        self.first=env[a]=Launch(env[a])
        self.second=env[b]=Launch(env[b])
        impl.paged_attention_fwd=FunctionType(op.__code__,env,op.__name__,op.__defaults__,op.__closure__)
        try:
            self.y=obj.local(source)
        finally:
            impl.paged_attention_fwd=op
        x,y=self.first,self.second
        self.acc=x.args[-1]
        assert y.args[0] is self.acc and self.y is y.args[1]
        assert x.called==y.called==1 and len(x.args)==7 and len(y.args)==2
        assert x.kw["SPLIT_K"]==y.kw["SPLIT_K"]==p["s"]
        assert x.kw["BLOCK_N"]==PAGE and x.kw["window_size"]<=0
        assert tuple(x.grid)==(obj.kv,p["s"],1) and tuple(y.grid)==(1,obj.h)
        assert self.acc.dtype==torch.float32 and self.acc.shape==(1,obj.h,p["s"],obj.d+2)
        for u,v in zip(x.args[:3],(obj.inputs[0],obj.pages[0,0],obj.pages[0,1]),strict=True):
            assert u.data_ptr()==v.data_ptr() and u.shape==v.shape and u.stride()==v.stride()
        assert x.kw["stride_oh"]==y.kw["stride_ah"]==p["s"]*(obj.d+2)

    def apply(self,z):
        info=setting(self.n,z)
        x,y=self.first,self.second
        assert x.kw["SPLIT_K"]==info["s"]
        grid=x.grid[0],info["grid"],1
        meta=dict(y.kw,SPLIT_K=info["read"])
        x.op[grid](*x.args,**x.kw)
        y.op[y.grid](*y.args,**meta)

    def reset(self,z):
        self.acc.fill_(torch.nan)
        self.y.fill_(torch.nan)
        # Only metadata of omitted producers is needed. Values must stay untouched.
        start=setting(self.n,z)["grid"]
        self.acc[:,:,start:,-2].fill_(-torch.inf)
        self.acc[:,:,start:,-1].zero_()

    def state(self,z):
        end=setting(self.n,z)["used"]
        used=self.acc[:,:,:end,:]
        extra=self.acc[:,:,end:,:]
        return bool((torch.isfinite(used).all() & (used[...,-1]>0).all() &
                     torch.isneginf(extra[...,-2]).all() & (extra[...,-1]==0).all() &
                     torch.isnan(extra[...,:-2]).all()).item())


def parent(k):
    if k=="aa":
        return "old"
    if k in (*FAMILY,"bb"):
        return "new"
    return k


def graph(run,obj,context):
    holder={a:Parts(obj,a) for a in run.order(PRIMARY)}
    handles={}
    logs={}
    for k in run.order(variants(obj.n)):
        item=holder[parent(k)]
        item.reset(k)
        for _ in range(2):
            item.apply(k)
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        item.apply(k)
        g.capture_end()
        handles[k]=g
        info=setting(obj.n,k)
        logs[k]=dict(**info,allocation=parent(k),pitch=item.acc.stride(1),plan=node_summary(launches(g)))
    for a,b in (("new","bb"),("old","aa")):
        assert logs[a]==logs[b]
    run.write("capture",plans=logs,children=REPEATS,edges=[0,15],bytes=torch.cuda.memory_allocated())
    stream=torch.cuda.current_stream().cuda_stream
    steps={(n,k):context.enter_context(chain(handles[k],stream,n))
           for n in run.order(REPEATS) for k in run.order(variants(obj.n))}
    return holder,steps,handles


def probe(obj,holder,ref):
    old=obj.local("old")
    new=obj.local("new")
    for i,x in enumerate(obj.inputs[1:]):
        assert torch.equal(obj.linear[0,i,obj.start:obj.n],x)
    ys={}
    quality={}
    for k in PRIMARY:
        item=holder[k]
        item.reset(k)
        item.apply(k)
        assert item.state(k)
        y=ys[k]=item.y.clone()
        quality[k]=dict(stock=evaluate(y,ref,"local"),old=evaluate(y,old,"local"),
                        output=signature((y,)))
    assert torch.equal(ys["old"],old) and torch.equal(ys["new"],new)
    return ys,quality


def validate(run,stage,n,parts,steps,ys,labels):
    findings={}
    for k in run.order(labels):
        item=parts[parent(k)]
        item.reset(k)
        steps[n,k]()
        findings[k]=dict(exact=torch.equal(item.y,ys[parent(k)]),neutral=item.state(k))
    run.write("check",stage=stage,copies=n,arms=findings)
    return all(q["exact"] and q["neutral"] for q in findings.values())


def elapsed(run,steps,labels,events):
    order=[[(n,k) for n in run.order(REPEATS) for k in run.order(labels)] for _ in range(BLOCKS)]
    start=sync_time()
    torch.cuda._sleep(10000000)
    i=0
    for batch in order:
        for n,k in batch:
            run.scratch.fill_(i%241)
            steps[1,k]()
            pre,post=events[i]
            i+=1
            pre.record()
            steps[n,k]()
            post.record()
    wall=sync_time()-start
    times={str(n):{k:[] for k in labels} for n in REPEATS}
    for i,(n,k) in enumerate(call for b in order for call in b):
        a,b=events[i]
        times[str(n)][k].append(round(a.elapsed_time(b)*1000,6))
    run.write("time",samples=times,blocks=BLOCKS,order=order,wall_s=wall,hw=telemetry())


def process(run,obj,docs,seq,clocks,smoke):
    with ExitStack() as ctx:
        for j,i in enumerate(seq):
            uid,tokens=docs[i]
            obj.assign(tokens)
            _,ref=obj.observe()
            if j==0:
                parts,steps,handles=graph(run,obj,ctx)
                assert len(handles)==len(variants(obj.n))
            run.tags["request"]=i
            source=cache_hash(obj.legacy)
            qkv=obj.check_input()
            answers,quality=probe(obj,parts,ref)
            same=signature((obj.pages[0],))
            calls=variants(obj.n)
            run.write("request",id=uid,document=hashed(tokens),prefix=hashed(tokens[:obj.n]),inputs=qkv,
                      history=source,page_digest=same,outputs=quality,reference=signature((ref,)))
            equal=all(v["stock"]["valid"] and v["old"]["valid"] for v in quality.values())
            equal&=torch.equal(answers["old"],answers["undo"])
            for n in run.order(REPEATS):
                equal&=validate(run,"before",n,parts,steps,answers,calls)
            if not smoke:
                elapsed(run,steps,calls,clocks)
            terminal={a:torch.equal(parts[a].y,answers[a]) for a in PRIMARY}
            for n in run.order(REPEATS):
                equal&=validate(run,"after",n,parts,steps,answers,calls)
            assert source==cache_hash(obj.legacy) and qkv==obj.check_input() and obj.prefix_ok()
            assert same==signature((obj.pages[0],))
            valid=equal and all(terminal.values())
            run.write("finish",terminal=terminal,valid=valid,intact=True,hw=telemetry())
            if not valid:
                print("Invalid",run.tags,flush=True)
            del run.tags["request"]
        sync_time()


@torch.no_grad()
def main(k,r,root,smoke):
    with session(root/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/z for z in FILES]) as run:
        net=model(k,"fp16")
        modules=load()
        docs=load_docs(k,r)
        run.write("configuration",model=k,run=r,source=records(),metadata=metadata(net),
                  repeats=REPEATS,blocks=BLOCKS,smoke=smoke)
        clocks=[]
        if not smoke:
            for _ in range(BLOCKS*len(REPEATS)*(len(NORMAL)+len(FAMILY))):
                events=tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
                for item in events:
                    item.record()
                clocks.append(events)
        for i,(q,seq) in enumerate(schedule(k,r,smoke)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start=sync_time()
            run.tags=dict(model=k,run=r,index=q["index"],n=q["n"],position=i)
            run.write("case",params=q,order=seq)
            process(run,Call(net,q,modules),docs,seq,clocks,smoke)
            wall=sync_time()-start
            run.write("case_end",wall_s=wall,peak=torch.cuda.max_memory_allocated(),hw=telemetry())
            print(k,r,i,q["n"],round(wall,2),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"decode_split")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    assert not args.smoke or args.out.resolve()!=(RESULTS/"decode_split").resolve()
    main(args.model,args.run,args.out,args.smoke)
