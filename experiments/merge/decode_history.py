"""D4. Replay public issue settings and previously measured MLA settings across five source files."""
from argparse import ArgumentParser
import ast
from contextlib import ExitStack
from functools import partial
import gc
from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

import torch

from experiments.pilot.common import load_py,session,sync_time,telemetry
from .build import CACHE,HERE,RESULTS
from .chain_driver import chain
from .decode_history_design import (ARMS,BLOCKS,HISTORY,LAYERS,MENU,PHASES,Published,
                                    SEED,copies,describe,schedule,seed,side)
from .decode_history_source import (ATTENTION,FILES,GIST,GIST_DIGEST,PATHS,check,digest,git)
from .driver_graph import launches
from .lineage_loader import Revision,extract
from .review_fix import Input,SOURCES,compare,ref,signature

ARTIFACTS=("DECODE_HISTORY.md","decode_history_source.py","decode_history.py","decode_history_design.py",
           "decode_history_sources.csv","decode_history_public.csv","lineage.csv","ship_ancestry.csv",*SOURCES)
TYPES={"bf16":torch.bfloat16,"fp8":torch.float8_e4m3fn}
FIRST="_fwd_grouped_kernel_stage1"
SECOND="_fwd_kernel_stage2"


def load():
    records=check()
    modules={}
    for state in HISTORY:
        obj=Revision(dict(pr=47410,project="sglang",operation="decode",before=PATHS[state],
                          path=ATTENTION),"before")
        d=records[state]
        assert obj.hashes=={ATTENTION:d["attention"],FILES["score"]:d["score"]}
        modules[state]=obj
    source=git("sglang","show",PATHS["parent"]+":"+FILES["metadata"])
    fn=extract(source,ast.FunctionDef,"get_num_kv_splits_triton")
    text="import triton\nimport triton.language as tl\n"+fn
    path=CACHE/"decode_history"/(digest(text)+".py")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        path.write_text(text)
    assert path.read_text()==text
    mod=load_py("history_splits_"+digest(text)[:16],path)
    return records,modules,mod.get_num_kv_splits_triton,digest(text)


def materialize(c,sm,scheduler,count=LAYERS,probe=False):
    """Construct the public normal-mode workload using its CPU seed and order."""
    b=c.batch
    n=c.length
    h,k,d,v=c.dimensions
    cap=c.cap(sm)
    device="cuda"
    g=torch.Generator(device="cpu").manual_seed(SEED)
    def tensor(*sizes):
        x=torch.randn(sizes,dtype=torch.float32,generator=g).bfloat16()
        return x.to(device)
    q=tensor(b,h*d).view(b,h,d)
    output=torch.empty_like(q)
    pools=[]
    metadata=[]
    for _ in range(count):
        layer=tuple(tensor(b*n+1,k,d).to(TYPES[c.cache]) for _ in range(2))
        pools.append(layer)
        # Sample one byte per 64 bytes of every row for an input integrity check.
        metadata.append([signature(x.view(torch.uint8)[:,:,::64]) for x in layer])
    ptr=torch.arange(b+1,dtype=torch.int32,device=device)*n
    indices=torch.arange(1,1+b*n,dtype=torch.int64,device=device)
    scores=torch.empty((b,h,cap,v),dtype=torch.float32,device=device)
    lse=torch.empty((b,h,cap),dtype=torch.float32,device=device)
    splits=torch.empty_like(ptr[:-1])
    uneven=torch.zeros((1,),dtype=torch.int32,device=device)
    if c.forced:
        splits.fill_(c.forced)
    else:
        lens=torch.full((b,),n,dtype=torch.int32,device=device)
        scheduler[(1,)](splits,lens,b,1,h,k,cap,sm,MAX_NUM_SEQ=256,uneven_batch_ptr=uneven)
    assert splits.tolist()==[c.requested(sm)]*b and int(uneven.item())==0
    args=dict(q=q,o=output,kv_indptr=ptr,kv_indices=indices,attn_logits=scores,attn_lse=lse,
              num_kv_splits=splits,max_kv_splits=cap,sm_scale=d**-.5,k_scale=1.,v_scale=1.,
              logit_cap=0.,xai_temperature_len=-1,has_mla=False,use_pdl=False,page_size=1,
              uneven_batch=uneven,enable_lean=False)
    params=[dict(**args,k_buffer=a,v_buffer=z) for a,z in pools]
    known=None if probe else [ref(q.to(TYPES[c.cache]),a[1:],z[1:],args["sm_scale"]) for a,z in pools]
    note=dict(seed=SEED,pool=b*n+1,q=signature(q),samples=metadata,indptr=signature(ptr),
              index=signature(indices),splits=splits.tolist(),index_width=8,scale=args["sm_scale"])
    return params,known,note


def put(c,sm,scheduler):
    if c.mode=="published":
        return materialize(c,sm,scheduler)
    x=Input(c,sm,scheduler)
    return [x.args],[x.expected],x.manifest()


def call(mod,a,c,kw):
    params=kw.copy()
    if side(a)!="parent":
        params["stop_at_request_splits"]=c.mode=="deterministic"
    return partial(mod.decode_attention_fwd,**params)


def probe_dtypes(run,scheduler,modules,sm):
    """Record the real compilation outcome for each candidate KV dtype on this GPU."""
    supported=[]
    for k in TYPES:
        c=Published(1,k)
        buffers,_,_=materialize(c,sm,scheduler,count=1,probe=True)
        errors={}
        for a in HISTORY:
            obj=modules[a]
            try:
                with obj.selected():
                    call(obj.mod,a,c,buffers[0])()
                sync_time()
            except Exception as error:
                if k!="fp8":
                    raise
                root=error
                while root.__cause__ is not None:
                    root=root.__cause__
                value=(str(root)+" "+str(error))[:4000]
                # Do not silently mask a source or environment failure.
                assert any(z in value.lower() for z in ("fp8","e4m3","float8")),value
                msg=re.sub(r"0x[0-9a-fA-F]{6,}","<address>",str(root))
                errors[a]=dict(name=type(root).__name__,detail=msg.splitlines()[-1][:300])
        if not errors:
            supported.append(k)
        run.write("probe",cache=k,passed=not errors,errors=errors)
        print("Mode",k,"excluded",errors,flush=True)
    assert "bf16" in supported
    return supported


def summary(t):
    return dict(cubin=sha256(t.asm["cubin"]).hexdigest(),regs=t.n_regs,spills=t.n_spills,
                smem=t.metadata.shared,warps=t.metadata.num_warps,loops=t.asm["ttir"].count("scf.for "))


class Observe:
    def __init__(self,fn):
        self.fn=fn
        self.observed=[]

    def __getitem__(self,grid):
        def launch(*args,**kw):
            v=self.fn[grid](*args,**kw)
            self.observed.append((tuple(grid),int(kw.get("SPLIT_STRIDE",0)),
                                  bool(kw.get("DYNAMIC_SPLIT_END",False)),bool(kw.get("V_TOKENS_LAST",False)),v))
            return v
        return launch

    def info(self,n):
        assert len(self.observed)==n
        u=self.observed[0]
        assert all(v[:4]==u[:4] and v[-1].asm["cubin"]==u[-1].asm["cubin"] for v in self.observed)
        return dict(grid=u[0],stride=u[1],dynamic=u[2],orientation=u[3],**summary(u[4]))


def touch(kw):
    for k in ("attn_lse","attn_logits","o"):
        kw[k].fill_(float("nan"))


def part(kw,c,sm):
    return tuple(kw[k][:,:,:c.live(sm)] for k in ("attn_logits","attn_lse"))


def lookup(kw,c,sm):
    z=part(kw,c,sm)
    assert all(bool(torch.isfinite(t).all()) for t in z)
    return [signature(t) for t in z]


def fingerprint(params):
    first=params[0]
    return dict(q=signature(first["q"]),indptr=signature(first["kv_indptr"]),index=signature(first["kv_indices"]),
                splits=first["num_kv_splits"].tolist(),
                pools=[[signature(w[k].view(torch.uint8)[:,:,::64]) for k in ("k_buffer","v_buffer")] for w in params])


def events():
    out=[]
    for _ in range(BLOCKS):
        row=[]
        for _ in MENU:
            group=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for event in group:
                event.record()
            row.append(group)
        out.append(row)
    return out


def stages(module,arm,c,params):
    phases={}
    def save(tag,fn):
        def record(*args,**kwargs):
            assert tag not in phases
            phases[tag]=partial(fn,*args,**kwargs)
            return fn(*args,**kwargs)
        return record
    with ExitStack() as stack:
        for tag,k in (("stage1","_decode_grouped_att_m_fwd"),("stage2","_decode_softmax_reducev_fwd")):
            stack.enter_context(patch.object(module,k,save(tag,getattr(module,k))))
        f=call(module,arm,c,params)
        f()
    assert tuple(phases)==("stage1","stage2")
    return dict(**phases,both=f)


def capture(ctx,run,c,sm,params,known,modules):
    stream=torch.cuda.current_stream().cuda_stream
    order=run.order(ARMS)
    graphs,actions,values,metadata={},{},{},{}
    layers=len(params)
    final={}
    count=copies(c)//layers
    assert count in (1,16)
    for a in order:
        obj=modules[side(a)]
        with obj.selected(),ExitStack() as stack:
            observed={}
            for k in (FIRST,SECOND):
                observed[k]=Observe(getattr(obj.mod,k))
                stack.enter_context(patch.object(obj.mod,k,observed[k]))
            cmds=[]
            results=[]
            tensors=[]
            for p,y in zip(params,known,strict=True):
                touch(p)
                parts=stages(obj.mod,a,c,p)
                z=p["o"].clone()
                inter=lookup(p,c,sm)
                results.append(dict(reference=compare(z,y),output=signature(z),partial=inter))
                tensors.append(z)
                cmds.append(parts)
            values[a]=tensors
            final[a]=cmds[-1]["stage2"]
            meta=metadata[a]=dict(layers=results,traces={})
            sync_time()
            for phase in PHASES:
                g=graphs[phase,a]=torch.cuda.CUDAGraph(keep_graph=True)
                g.capture_begin()
                for parts in cmds:
                    parts[phase]()
                g.capture_end()
                meta["traces"][phase]=launches(g)
                for n in sorted({1,count}):
                    actions[phase,a,n]=ctx.enter_context(chain(g,stream,n))
            meta["first"]=observed[FIRST].info(3*layers)
            meta["second"]=observed[SECOND].info(2*layers)
    ok=True
    for a,meta in metadata.items():
        for i,row in enumerate(meta["layers"]):
            y=values[a][i]
            row["old"]=compare(y,values["parent"][i])
            row["previous"]=compare(y,values["orientation"][i])
            good=not row["reference"]["bad"] and not row["old"]["bad"]
            ok=ok and good
            if a!=side(a):
                first=metadata[side(a)]["layers"][i]
                assert row["output"]==first["output"] and row["partial"]==first["partial"]
    run.write("capture",order=order,results=metadata)
    return graphs,actions,values,metadata,final,ok


def verify(run,c,sm,params,actions,values,metadata,final,stage):
    p=params[-1]
    order=run.order(range(len(MENU)))
    passed={}
    for n in sorted({1,copies(c)//len(params)}):
        checks=passed[n]=[False]*len(MENU)
        for i in order:
            k,a=MENU[i]
            touch(p)
            actions[k,a,n]()
            partials=lookup(p,c,sm)
            if k=="stage1":
                final[a]()
            checks[i]=partials==metadata[a]["layers"][-1]["partial"] and torch.equal(p["o"],values[a][-1])
    run.write("check",stage=stage,order=order,passed=passed)
    return all(all(w) for w in passed.values())


def measure(run,c,params,actions,values,final,clock):
    y=params[-1]["o"]
    count=copies(c)//len(params)
    logs=torch.empty((BLOCKS,len(MENU),*y.shape),device=y.device,dtype=y.dtype)
    refs=torch.stack([values[a][-1] for _,a in MENU])
    places=[[logs[j,i] for i in range(len(MENU))] for j in range(BLOCKS)]
    order=[run.order(range(len(MENU))) for _ in range(BLOCKS)]
    start=sync_time()
    torch.cuda._sleep(10000000)
    for j,group in enumerate(order):
        for pos,i in enumerate(group):
            k,a=MENU[i]
            run.scratch.fill_((i+j)%241)
            actions[k,a,1]()
            t0,t1=clock[j][pos]
            t0.record()
            actions[k,a,count]()
            t1.record()
            if k=="stage1":
                final[a]()
            places[j][i].copy_(y)
    elapsed=sync_time()-start
    raw=[[round(a.elapsed_time(b)*1000,6) for a,b in row] for row in clock]
    ok=(logs==refs.unsqueeze(0)).flatten(2).all(dim=2).sum(dim=0).tolist()
    run.write("time",order=order,elapsed_us=raw,wall_s=elapsed,exact=ok,hw=telemetry())
    return ok==[BLOCKS]*len(MENU)


def one(run,c,sm,clock,modules,scheduler,smoke):
    params,known,note=put(c,sm,scheduler)
    mark=fingerprint(params)
    assert all(note[k]==mark[k] for k in ("splits","indptr","index","q"))
    if "samples" in note:
        assert note["samples"]==mark["pools"]
    run.write("case",spec=describe(c,sm),inputs=note,reference=[signature(x) for x in known])
    with ExitStack() as ctx:
        graphs,actions,values,metadata,final,numeric=capture(ctx,run,c,sm,params,known,modules)
        assert len(graphs)==len(MENU)
        ok=verify(run,c,sm,params,actions,values,metadata,final,"before") and numeric
        if ok and not smoke:
            ok=measure(run,c,params,actions,values,final,clock)
        ok=verify(run,c,sm,params,actions,values,metadata,final,"after") and ok
        assert fingerprint(params)==mark
        sync_time()
    return ok


@torch.no_grad()
def main(folder,r,smoke):
    with session(folder/f"history-{r}.jsonl.gz",seed(r),[HERE/p for p in ARTIFACTS]) as run:
        sm=torch.cuda.get_device_properties(0).multi_processor_count
        records,modules,scheduler,h=load()
        run.write("configuration",run=r,sm=sm,commits=records,scheduler=h,smoke=smoke,
                  blocks=BLOCKS,arms=ARMS,menu=MENU,public=GIST,benchmark=GIST_DIGEST,
                  allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        supported=probe_dtypes(run,scheduler,modules,sm)
        invalid=[]
        clock=None if smoke else events()
        for j,c in enumerate(schedule(r,supported)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start=sync_time()
            run.tags=dict(run=r,position=j,case=c.key)
            ok=one(run,c,sm,clock,modules,scheduler,smoke)
            sec=sync_time()-start
            if not ok:
                invalid.append(c.key)
            run.write("case_end",passed=ok,intact=True,wall_s=sec,bytes=torch.cuda.max_memory_allocated(),
                      hw=telemetry())
            print("History",r,j+1,c.key,round(sec,2),"s",ok,flush=True)
        print("Complete",r,"invalid",invalid,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"decode_history")
    opt=cli.parse_args()
    assert not opt.smoke or opt.out.resolve()!=(RESULTS/"decode_history").resolve()
    main(opt.out,opt.run,opt.smoke)
