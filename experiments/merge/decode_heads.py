"""M2e. Re-represent the same real attention data under different head geometry."""
from argparse import ArgumentParser
from contextlib import ExitStack
import gc
from pathlib import Path
from types import FunctionType

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .backend import (Call,cache_hash,evaluate,hashed,load,load_docs,metadata,model,
                      node_summary,records,signature)
from .build import HERE,RESULTS
from .chain_driver import chain
from .decode_heads_design import (ARMS,BLOCKS,COPIES,DUP,MENU,MODEL,PAGE,SHAPES,schedule,seed)
from .decode_split import FILES as INPUTS,Launch
from .driver_graph import launches

FILES=(*INPUTS,"DECODE_HEADS.md","decode_heads_design.py","decode_heads.py")
SENTINEL=-1337.


class Buffers:
    """Identical base addresses across all shapes and clocked launches of a length."""
    def __init__(self,cap):
        self.cap=cap
        def half(n):
            return torch.full((n,),SENTINEL,dtype=torch.float16,device="cuda")
        self.q=half(16*128)
        self.k=half(cap*PAGE*8*128)
        self.v=half(cap*PAGE*8*128)
        self.y=half(16*128)
        self.acc=torch.empty(16*64*130,dtype=torch.float32,device="cuda")

    def views(self,c,values=None):
        q,k,v,y,a=(self.q,self.k,self.v,self.y,self.acc) if values is None else values
        p=c.pitches()
        def head(z):
            return z.as_strided((1,c.h,c.d),p["q"])
        def block(z):
            return z.as_strided((self.cap,PAGE,c.k,c.d),p["k"])
        return head(q),block(k),block(v),head(y),a.as_strided((1,c.h,64,c.d+2),p["a"])

    def pointers(self):
        return tuple(t.data_ptr() for t in (self.q,self.k,self.v,self.y,self.acc))


class Geometry:
    def __init__(self,buf,c,obj):
        self.buf=buf
        self.c=c
        self.obj=obj
        c.verify()
        self.used=(obj.n+PAGE-1)//PAGE
        assert self.used<=4 and (obj.h,obj.kv,obj.d,obj.count)==(14,2,64,1)
        self.q,self.k,self.v,self.y,self.acc=buf.views(c)
        assert tuple(x.data_ptr() for x in (self.q,self.k,self.v,self.y,self.acc))==buf.pointers()
        self.src=torch.tensor(c.query(),device="cuda")
        self.kv=torch.tensor(c.cache(),device="cuda")
        self.project=torch.tensor(c.recover(),device="cuda")
        self.inputs=tuple(torch.full_like(t,SENTINEL) for t in (buf.q,buf.k,buf.v))
        self.origins={}
        self.guards=torch.ones_like(buf.acc,dtype=torch.bool)
        self.guards.as_strided(self.acc.shape,self.acc.stride()).fill_(False)
        for g in sorted({u for u,v in ARMS.values()}):
            storage=self.origins[g]=torch.full_like(buf.acc,torch.nan)
            a=storage.as_strided(self.acc.shape,self.acc.stride())
            a[:,:,g:,-2].fill_(-torch.inf)
            a[:,:,g:,-1].zero_()

    def prepare(self):
        q,k,v,_,_=self.buf.views(self.c,(*self.inputs,self.buf.y,self.buf.acc))
        obj=self.obj
        for dest,src,ids in zip((q,k,v),(obj.inputs[0],obj.pages[0,0],obj.pages[0,1]),
                                (self.src,self.kv,self.kv),strict=True):
            assert src.size(-1)==64
            dest.zero_()
            dest[...,:64].copy_(src.index_select(-2,ids))
        # A second check indexes every represented KV vector by query head.
        for dest,original in ((k,obj.pages[0,0]),(v,obj.pages[0,1])):
            expanded=dest[...,:64].repeat_interleave(self.c.h//self.c.k,dim=-2)
            actual=expanded.index_select(-2,self.project)
            assert torch.equal(actual,original.repeat_interleave(7,dim=-2))
        assert torch.equal(q[...,:64].index_select(-2,self.project),obj.inputs[0])

    def reset(self,arm):
        g,r=ARMS[arm]
        buf=self.buf
        for a,b in zip((buf.q,buf.k,buf.v),self.inputs,strict=True):
            a.copy_(b)
        buf.acc.copy_(self.origins[g])
        buf.y.fill_(SENTINEL)

    def forward(self,record):
        obj=self.obj
        module=obj.ops["new"]
        op=module.paged_attention_fwd
        assert module.scale==.125
        if record:
            env=op.__globals__.copy()
            for name,a in (("first","_fwd_grouped_split_kernel"),("second","_reduce_split_kernel")):
                env[a]=Launch(env[a])
                setattr(self,name,env[a])
            op=FunctionType(op.__code__,env,op.__name__,op.__defaults__,op.__closure__)
        op(self.q,self.k,self.v,self.y,obj.info.block_offsets,kv_seqlens=obj.info.kv_seqlens,
           window_size=module.sliding_window,sm_scale=module.scale,logit_softcapping=module.logit_softcapping)
        if record:
            x,y=self.first,self.second
            assert x.called==y.called==1 and x.args[-1] is y.args[0] and y.args[1] is self.y
            assert tuple(x.grid)==(self.c.k,64,1) and tuple(y.grid)==(1,self.c.h)
            assert x.kw["SPLIT_K"]==y.kw["SPLIT_K"]==64 and x.kw["BLOCK_N"]==64
            assert x.kw["num_warps"]==y.kw["num_warps"]==4
            assert x.kw["BLOCK_DMODEL"]==x.kw["BLOCK_DV"]==y.kw["BLOCK_DV"]==self.c.d
            assert x.kw["kv_group_num"]==self.c.h//self.c.k and x.kw["num_heads_q"]==self.c.h
            assert x.args[3]==.125 and not x.kw["shared_kv"]
            # Redirect the temporary obtained from the historical call.
            sa=self.acc.stride()
            x.args=(*x.args[:-1],self.acc)
            y.args=(self.acc,self.y)
            x.kw.update(stride_obs=sa[0],stride_oh=sa[1],stride_ok=sa[2],stride_od=sa[3])
            y.kw.update(stride_abs=sa[0],stride_ah=sa[1],stride_ak=sa[2],stride_ad=sa[3])

    def apply(self,arm):
        g,r=ARMS[arm]
        x,y=self.first,self.second
        x.op[(self.c.k,g,1)](*x.args,**x.kw)
        y.op[y.grid](*y.args,**dict(y.kw,SPLIT_K=r))

    def integrity(self):
        b=self.buf
        active=self.acc[:,:,:self.used,:]
        inactive=self.acc[:,:,self.used:,:]
        good=(torch.isfinite(active).all() & (active[...,-1]>0).all() &
              torch.isnan(inactive[...,:-2]).all() & torch.isneginf(inactive[...,-2]).all() &
              (inactive[...,-1]==0).all() & torch.isnan(b.acc[self.guards]).all())
        for a,v in zip((b.q,b.k,b.v),self.inputs,strict=True):
            good&=(a==v).all()
        return bool(good.item())

    def restore(self):
        return self.y[...,:64].index_select(1,self.project)

    def truth(self,history,ref,record):
        self.prepare()
        self.reset("g64r64")
        self.forward(record)
        y=self.restore()
        copied=torch.equal(y.index_select(1,self.src),self.y[...,:64])
        padded=not torch.count_nonzero(self.y[...,64:]).item()
        sentinel=torch.full_like(self.buf.y,SENTINEL)
        sentinel.as_strided(self.y.shape,self.y.stride()).copy_(self.y)
        guard=torch.equal(self.buf.y,sentinel)
        a=evaluate(y,history,"local")
        b=evaluate(y,ref,"local")
        self.direct=self.buf.y.clone()
        valid=a["valid"] and b["valid"] and copied and padded and guard and (self.c.h!=14 or a["exact"])
        return dict(history=a,stock=b,copies=copied,padded=padded,guard=guard,valid=valid,
                    projected=signature((y,)),output=signature((self.y,)))


def capture(run,parts,ctx):
    kept={}
    plans={}
    actions={}
    stream=torch.cuda.current_stream().cuda_stream
    for i in run.order(range(len(MENU))):
        key,arm=MENU[i]
        block=parts[key]
        block.reset(arm)
        for _ in range(2):
            block.apply(arm)
        sync_time()
        g=kept[i]=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        block.apply(arm)
        g.capture_end()
        plans.setdefault(key,{})[arm]=node_summary(launches(g))
        for copies in (1,COPIES):
            actions[i,copies]=ctx.enter_context(chain(g,stream,copies))
    specs={}
    for key,x in parts.items():
        layout=x.c.pitches()
        assert all(tuple(layout[k])==v.stride() for k,v in (
            ("q",x.q),("k",x.k),("k",x.v),("q",x.y),("a",x.acc)))
        specs[key]=dict(**x.c.coordinates(),pitches=layout,split=x.first.kw["SPLIT_K"],block=x.first.kw["BLOCK_H"])
        assert all(plans[key][a]==plans[key][b] for a,b in DUP.items())
    run.write("capture",plans=plans,shapes=specs,pointer_groups=1,copies=[1,COPIES],
              bytes=torch.cuda.memory_allocated())
    return kept,actions


def verify(run,stage,parts,actions):
    checks={}
    for i in run.order(range(len(MENU))):
        key,arm=MENU[i]
        x=parts[key]
        x.reset(arm)
        actions[i,COPIES]()
        record=dict(exact=torch.equal(x.direct,x.buf.y),integrity=x.integrity())
        checks[i]=record
    run.write("validation",stage=stage,checks=checks)
    return [all(checks[i].values()) for i in range(len(MENU))]


def measure(run,buf,parts,actions,events):
    nap=range(len(MENU))
    order=[run.order(nap) for j in range(BLOCKS)]
    logs=torch.empty((BLOCKS,len(MENU),buf.y.numel()),device=buf.y.device,dtype=buf.y.dtype)
    # Capture a copy of every final result outside the start/stop interval.
    outputs=[[logs[j,i] for i in nap] for j in range(BLOCKS)]
    reference=torch.stack([parts[key].direct for key,arm in MENU])
    warm=[actions[i,1] for i in nap]
    body=[actions[i,COPIES] for i in nap]
    start=sync_time()
    torch.cuda._sleep(10000000)
    k=0
    for j,series in enumerate(order):
        for i in series:
            p,arm=MENU[i]
            parts[p].reset(arm)
            run.scratch.fill_(k%241)
            warm[i]()
            a,b=events[k]
            k+=1
            a.record()
            body[i]()
            b.record()
            outputs[j][i].copy_(buf.y)
    elapsed=sync_time()-start
    values=[[] for i in nap]
    for k,i in enumerate(j for block in order for j in block):
        a,b=events[k]
        values[i].append(round(a.elapsed_time(b)*1000,6))
    keep=(logs==reference.unsqueeze(0)).all(dim=2).sum(dim=0).tolist()
    run.write("time",order=order,samples=values,wall_s=elapsed,exact=keep,hw=telemetry())
    return [v==BLOCKS for v in keep]


def block(run,net,modules,q,docs,seq,clocks,smoke):
    obj=Call(net,q,modules)
    buf=Buffers(obj.capacity)
    parts={a:Geometry(buf,c,obj) for a,c in SHAPES.items()}
    assert len({x.buf.pointers() for x in parts.values()})==1
    with ExitStack() as ctx:
        for j,i in enumerate(seq):
            uid,tokens=docs[i]
            obj.assign(tokens)
            _,ref=obj.observe()
            hist=cache_hash(obj.legacy)
            qkv=obj.check_input()
            direct=obj.local("new")
            page=signature((obj.pages[0],))
            truth={key:parts[key].truth(direct,ref,j==0) for key in run.order(parts)}
            if j==0:
                kept,actions=capture(run,parts,ctx)
                assert len(kept)==len(MENU)
            run.tags["request"]=i
            run.write("request",doc=uid,document=hashed(tokens),token_digest=hashed(tokens[:obj.n]),
                      history=hist,inputs=qkv,page_digest=page,reference=signature((ref,)),
                      source=signature((direct,)),probes=truth)
            before=verify(run,"before",parts,actions)
            measured=measure(run,buf,parts,actions,clocks) if not smoke else [True]*len(MENU)
            after=verify(run,"after",parts,actions)
            valid={}
            for step,(key,arm) in enumerate(MENU):
                other=("fixed" if key.startswith("compact-") else "compact")+key[key.index("-"):]
                same=truth[key]["output"]==truth[other]["output"]
                valid[step]=truth[key]["valid"] and same and before[step] and after[step] and measured[step]
            assert hist==cache_hash(obj.legacy) and qkv==obj.check_input() and obj.prefix_ok()
            assert page==signature((obj.pages[0],))
            run.write("finish",decisions=valid,intact=True,hw=telemetry())
            if not all(valid.values()):
                print("check failed",run.tags,sum(not x for x in valid.values()),flush=True)
            del run.tags["request"]
        sync_time()


@torch.no_grad()
def main(r,out,smoke):
    with session(out/f"{MODEL}-{r}.jsonl.gz",seed(r),[HERE/z for z in FILES]) as run:
        net=model(MODEL,"fp16")
        modules=load()
        docs=load_docs(MODEL,r)
        run.write("configuration",run=r,source=records(),metadata=metadata(net),smoke=smoke,
                  copies=COPIES,blocks=BLOCKS,menu=MENU)
        clocks=[]
        if not smoke:
            for _ in range(BLOCKS*len(MENU)):
                pair=tuple(torch.cuda.Event(enable_timing=True) for i in range(2))
                for x in pair:
                    x.record()
                clocks.append(pair)
        for pos,(q,seq) in enumerate(schedule(r,smoke)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start=sync_time()
            run.tags=dict(run=r,n=q["n"],position=pos)
            run.write("case",params=q,order=seq)
            block(run,net,modules,q,docs,seq,clocks,smoke)
            elapsed=sync_time()-start
            run.write("case_end",wall_s=elapsed,peak=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("Length",q["n"],len(seq),"requests",round(elapsed,2),"s",flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"decode_heads")
    a=cli.parse_args()
    assert not a.smoke or a.out.resolve()!=(RESULTS/"decode_heads").resolve()
    main(a.run,a.out,a.smoke)
