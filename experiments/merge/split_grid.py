"""D3. A loop with a fixed binary to isolate the launch grid from specialization."""
from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.common import load_py,session,sync_time,telemetry
from .build import HERE,CACHE,RESULTS
from .chain_driver import chain
from .driver_graph import launches
from .review_fix import (Input,SOURCES,load,ref,signature,compare,random_input)
from .review_fix_source import ATTENTION,COMMITS,digest,git
from .split_grid_design import (ARMS,BLOCKS,COPIES,HIST,REPLACE,RUNTIME,code,plan,schedule,seed)

FILES=("SPLIT_GRID.md","split_grid.py","split_grid_design.py",*SOURCES)
FIRST="_fwd_grouped_kernel_stage1"
SECOND="_fwd_kernel_stage2"


def runtime(obj):
    """Change only the actual step of the positive-stride loop."""
    raw=git("sglang","show",COMMITS["fixed"]+":"+ATTENTION)
    assert digest(raw)==obj.hashes[ATTENTION]
    text=code(raw)
    path=CACHE/"split_grid"/(digest(text)+".py")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        path.write_text(text)
    assert path.read_text()==text
    with obj.selected():
        mod=load_py("history_stride_"+digest(text)[:16],path)
    return getattr(mod,FIRST),digest(text)


class Buffer:
    """Within a trio Q and KV addresses and values never change. Metadata uses in-place copies."""
    def __init__(self,group,sm,scheduler):
        self.group=group
        self.sm=sm
        self.x=x=Input(group.case,sm,scheduler)
        b=group.case.batch
        self.meta=[]
        self.refs=[]
        self.visible=[]
        self.target=(x.splits,x.args["kv_indptr"],x.args["kv_indices"])
        if group.trio:
            # Leave space beyond each active prefix, with the same pitch at all three lengths.
            pitch=group.case.length+128
            salt=672000+group.case.length
            x.k=random_input((8*pitch,1,576),salt)[:b*pitch]
            x.v=x.k[:,:,:512]
            x.args.update(k_buffer=x.k,v_buffer=x.v,kv_indices=self.target[2].new_empty(b*(group.case.length+1)))
            self.target=self.target[:2]+(x.args["kv_indices"],)
            index=torch.arange(b*pitch,device="cuda",dtype=torch.int32).view(b,pitch)
            for c in group.members:
                n=c.length
                splits=x.splits.new_full((b,),c.requested(sm))
                ptr=torch.arange(b+1,device="cuda",dtype=torch.int32)*n
                used=index[:,:n].contiguous().view(-1)
                slots=self.target[2].new_full(self.target[2].shape,-1)
                slots[:used.numel()].copy_(used)
                self.meta.append((splits,ptr,slots))
                k=x.k.index_select(0,used)
                self.refs.append(ref(x.q,k,k[:,:,:512],x.scale))
                self.visible.append(dict(pitch=pitch,active=signature(k),
                                         common=signature(k.view(b,n,1,576)[:,:group.case.length-1])))
        else:
            self.meta=[tuple(t.clone() for t in self.target)]
            self.refs=[x.expected]
            self.visible=[dict(pitch=group.case.length)]
        self.pointers=self.addresses()

    def addresses(self):
        return {k:t.data_ptr() for k,t in self.x.args.items() if isinstance(t,torch.Tensor)}

    def use(self,i):
        self.x.case=self.group.members[i]
        self.x.expected=self.refs[i]
        if self.group.trio:
            for dst,src in zip(self.target,self.meta[i],strict=True):
                dst.copy_(src)

    def manifest(self):
        assert self.pointers==self.addresses()
        out=[]
        for i,t in enumerate(self.visible):
            self.use(i)
            assert all(torch.equal(a,b) for a,b in zip(self.target,self.meta[i],strict=True))
            out.append(dict(inputs=self.x.manifest(),**t))
        return out


class Call:
    """Observe the actual JIT kernel, overriding only the grid extent and loop flag when requested."""
    def __init__(self,fn,key,c,sm,arm):
        self.fn=fn
        self.key=key
        self.cfg=plan(c,sm,arm)
        self.arm=arm
        self.log=[]

    def __getitem__(self,grid):
        def invoke(*args,**kwargs):
            shape=tuple(grid)
            requested=kwargs.get("SPLIT_STRIDE",0)
            override=self.key==FIRST and self.arm not in HIST
            if override:
                shape=shape[:2]+(self.cfg["width"],)
                kwargs["SPLIT_STRIDE"]=self.cfg["stride"]
            if self.key==FIRST:
                assert shape[2]==self.cfg["width"] and kwargs.get("SPLIT_STRIDE",0)==self.cfg["stride"]
            f=self.fn[shape](*args,**kwargs)
            self.log.append((tuple(grid),shape,requested,kwargs.get("SPLIT_STRIDE",0),f))
            return f
        return invoke

    def details(self):
        assert len(self.log)==2
        (original,new,a,b,f),(original2,new2,c,d,g)=self.log
        assert (original,new,a,b)==(original2,new2,c,d)
        assert f.asm["cubin"]==g.asm["cubin"]
        return dict(original=original,shape=new,original_stride=a,stride=b,
                    cubin=sha256(f.asm["cubin"]).hexdigest(),regs=f.n_regs,
                    spills=f.n_spills,smem=f.metadata.shared,warps=f.metadata.num_warps)


def capture(ctx,run,buf,modules,dynamic):
    stream=torch.cuda.current_stream().cuda_stream
    graphs={}
    actions={}
    values={}
    trace={}
    x=buf.x
    order=run.order(range(len(buf.group.jobs)))
    for i in order:
        slot,arm=buf.group.jobs[i]
        buf.use(slot)
        old=arm in ("base","aa")
        obj=modules["base" if old else "fixed"]
        with obj.selected(),ExitStack() as stack:
            calls={}
            for k in (FIRST,SECOND):
                fn=dynamic if arm in RUNTIME and k==FIRST else getattr(obj.mod,k)
                calls[k]=Call(fn,k,x.case,buf.sm,arm)
                stack.enter_context(patch.object(obj.mod,k,calls[k]))
            params=x.args.copy()
            if not old:
                params["stop_at_request_splits"]=x.case.mode=="deterministic"
            invoke=partial(obj.mod.decode_attention_fwd,**params)
            x.poison()
            invoke()
            y=values[i]=x.y.clone()
            z=x.intermediate(buf.sm)
            sync_time()
            g=graphs[i]=torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            invoke()
            g.capture_end()
            trace[i]=dict(position=i,slot=slot,arm=arm,plan=plan(x.case,buf.sm,arm),
                          first=calls[FIRST].details(),second=calls[SECOND].details(),
                          trace=launches(g),intermediate=z,reference=compare(y,x.expected),output=signature(y))
            for n in (1,COPIES):
                actions[i,n]=ctx.enter_context(chain(g,stream,n))
    valid=True
    for i,(slot,arm) in enumerate(buf.group.jobs):
        def get(name):
            return buf.group.jobs.index((slot,name))
        u=trace[i]
        u["old"]=compare(values[i],values[get("base")])
        u["final"]=compare(values[i],values[get("fixed")])
        u["same"]=u["intermediate"]==trace[get("fixed")]["intermediate"]
        u["same_old"]=u["intermediate"]==trace[get("base")]["intermediate"]
        good=not (u["reference"]["bad"] or u["old"]["bad"])
        if arm not in ("base","aa"):
            good=good and u["same"] and not u["final"]["changed"]
        else:
            good=good and u["same_old"] and not u["old"]["changed"]
        valid=good and valid
    run.write("capture",order=order,arms=[trace[i] for i in range(len(trace))])
    return graphs,actions,values,valid


def verify(run,buf,actions,values,stage):
    order=run.order(range(len(values)))
    valid={}
    for n in (1,COPIES):
        valid[n]=[False]*len(values)
        for i in order:
            buf.use(buf.group.jobs[i][0])
            buf.x.poison()
            actions[i,n]()
            valid[n][i]=torch.equal(buf.x.y,values[i])
    run.write("check",stage=stage,order=order,passed=valid)
    return all(all(g) for g in valid.values())


def measure(run,buf,actions,values,events):
    logs=torch.empty((BLOCKS,len(values),*buf.x.y.shape),device="cuda",dtype=buf.x.y.dtype)
    copies=[[logs[j,i] for i in range(len(values))] for j in range(BLOCKS)]
    orders=[run.order(range(len(values))) for j in range(BLOCKS)]
    refval=torch.stack([values[i] for i in range(len(values))])
    start=sync_time()
    torch.cuda._sleep(10000000)
    for j,order in enumerate(orders):
        for pos,i in enumerate(order):
            buf.use(buf.group.jobs[i][0])
            run.scratch.fill_((i+j)%241)
            actions[i,1]()
            a,b=events[j][pos]
            a.record()
            actions[i,COPIES]()
            b.record()
            copies[j][i].copy_(buf.x.y)
    elapsed=sync_time()-start
    raw=[[round(a.elapsed_time(b)*1000,6) for a,b in group[:len(values)]] for group in events]
    exact=(logs==refval.unsqueeze(0)).flatten(2).all(dim=2).sum(dim=0).tolist()
    run.write("time",order=orders,elapsed_us=raw,wall_s=elapsed,exact=exact,hw=telemetry())
    return all(v==BLOCKS for v in exact)


def one(run,t,sm,events,modules,dynamic,scheduler,smoke):
    buf=Buffer(t,sm,scheduler)
    inputs=buf.manifest()
    run.write("case",spec=t.describe(sm),inputs=inputs)
    with ExitStack() as ctx:
        graphs,actions,values,numerical=capture(ctx,run,buf,modules,dynamic)
        assert len(graphs)==len(t.jobs)
        ok=verify(run,buf,actions,values,"before") and numerical
        if ok and not smoke:
            ok=measure(run,buf,actions,values,events)
        ok=verify(run,buf,actions,values,"after") and ok
        assert buf.manifest()==inputs
        sync_time()
    return ok


@torch.no_grad()
def main(r,folder,smoke):
    with session(folder/f"grid-{r}.jsonl.gz",seed(r),[HERE/f for f in FILES]) as run:
        sm=torch.cuda.get_device_properties(0).multi_processor_count
        info,modules,scheduler,source=load()
        dynamic,h=runtime(modules["fixed"])
        run.write("configuration",run=r,sm=sm,commits=info,scheduler=source,smoke=smoke,
                  blocks=BLOCKS,copies=COPIES,arms=ARMS,substitution=REPLACE,modified=h,
                  allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        events=[]
        if not smoke:
            for _ in range(BLOCKS):
                events.append([])
                for _ in range(3*len(ARMS)):
                    pair=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    for event in pair:
                        event.record()
                    events[-1].append(pair)
        invalid=[]
        for pos,t in enumerate(schedule(r)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            begin=sync_time()
            run.tags=dict(run=r,position=pos,case=t.key)
            ok=one(run,t,sm,events,modules,dynamic,scheduler,smoke)
            elapsed=sync_time()-begin
            if not ok:
                invalid.append(t.key)
            run.write("case_end",passed=ok,intact=True,wall_s=elapsed,
                      bytes=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("Grid",r,pos+1,t.key,round(elapsed,2),"s",ok,flush=True)
        print("Complete",r,"invalid",invalid,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"split_grid")
    opt=cli.parse_args()
    assert not opt.smoke or opt.out.resolve()!=(RESULTS/"split_grid").resolve()
    main(opt.run,opt.out,opt.smoke)
