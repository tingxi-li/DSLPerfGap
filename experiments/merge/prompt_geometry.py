"""8K. Change q/kv replication and padding without changing the target attention."""
from argparse import ArgumentParser
from contextlib import ExitStack,contextmanager
from functools import partial
import gc
import inspect
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from experiments.pilot.common import compare,load_py,session,sync_time,telemetry
from .build import HERE,RESULTS
from .kv_git import HistoricalPages
from .kv_git_build import DIR,read,save,sha
from .long_prompt import FILES,Follow,gold,sources
from .long_design import UNIFIED
from .prefill import OVERRIDE,Probe
from .prompt_geometry_design import (ARMS,BLOCKS,CELLS,JOBS,LENGTHS,NEW,OLD,SCALE,SOURCE,
                                     WIDTHS,cases,label,plan,seed,specialize)
from .review_fix import signature

CODE=FILES+[str(HERE/f) for f in ("PROMPT_GEOMETRY.md","prompt_geometry_design.py",
                                 "prompt_geometry.py","prefill.py","review_fix.py")]


def setup():
    api=Follow()
    base=sources()
    previous=read(SOURCE+"^1",UNIFIED)
    assert specialize(previous,"both")==read(SOURCE,UNIFIED)
    functions={}
    hashes={}
    for a in NEW:
        txt=base["skip" if a in ("skip","bound") else "new"]
        variant=specialize(txt,a)
        hashes[a]=sha(variant)
        if txt==variant:
            functions[a]=api.fns["new" if a=="bb" else a]
        else:
            path=DIR/"long"/("geometry_"+hashes[a][:16]+".py")
            save(path,variant)
            functions[a]=load_py("vllm.attention.ops.prefill_"+a,path).unified_attention
    return api,functions,hashes


@contextmanager
def use(api,functions,a,observations):
    """Patch the real V1 wrapper's globals and record exact compiled launch metadata."""
    with ExitStack() as stack:
        if a in OLD:
            targets=((api.git.context,"_fwd_kernel",OVERRIDE.get(a)),
                     (api.git.old,"kernel_paged_attention_2d",None))
        else:
            stack.enter_context(patch.dict(api.forward,{"unified_attention":functions[a]}))
            targets=((functions[a],"kernel_unified_attention_2d",None),)
        for fn,key,settings in targets:
            if observations is not None or settings:
                scope=inspect.unwrap(fn).__globals__
                stack.enter_context(patch.dict(scope,{key:Probe(scope[key],settings,observations)}))
        yield


def expanded(t,n,repeat,d):
    y=t[:n].repeat_interleave(repeat,dim=1)
    if d==128:
        y=torch.nn.functional.pad(y,(0,64))
    assert torch.equal(y[:,::repeat,:64],t[:n])
    return y


def pack(api,tensors,n,h,ratio,d):
    kv=h//ratio
    m=NS(dtype=tensors[0].dtype,config=NS(num_hidden_layers=1,num_key_value_heads=kv,num_attention_heads=h),
         model=NS(layers=[NS(self_attn=NS(head_dim=d))]))
    q,k,v=(expanded(x,n,f,d) for x,f in zip(tensors,(h//16,kv//2,kv//2),strict=True))
    store=HistoricalPages(m,n,n,git=api.git)
    store.args["softmax_scale"]=SCALE
    store.load([(k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0))])
    assert store.args["max_seqlen_k"]==store.args["max_seqlen_q"]==n
    assert store.layers[0]["key_cache"].stride(-1)==store.layers[0]["value_cache"].stride(-1)==1
    return store,q,k,v


def capture(api,functions,packs,arm,d,seen=None):
    store,q,k,v=packs[d]
    with use(api,functions,arm,seen):
        return store.invoke(api.git.operators,0,"old" if arm in OLD else "new",q,k,v,True)


def records(y,reference,h,d):
    keep=y[:,::h//16,:64]
    z=compare(keep.float(),reference)
    repeated=torch.equal(y,y[:,::h//16].repeat_interleave(h//16,dim=1))
    zeros=d==64 or int(torch.count_nonzero(y[:,:,64:]))==0
    return dict(projected=signature(keep),copies=repeated,padding=zeros,l2=z["rel_l2"],finite=z["finite"],
                valid=bool(repeated and zeros and z["finite"] and z["rel_l2"]<=.002))


def check(run,packs,graphs,stage,direct,reference,h):
    ok=True
    for d,a in JOBS:
        tag=label(d,a)
        replay,y=graphs[tag]
        packs[d][0].clear_suffix()
        y.fill_(float("nan"))
        replay()
        same=torch.equal(direct[tag],y)
        parent="old" if a in OLD else "new"
        exact=torch.equal(y,direct[label(d,parent)])
        narrow=torch.equal(y[:,:,:64],direct[label(64,a)])
        item=records(y,reference,h,d)
        good=item["valid"] and same and (a not in ("aa","bb") or exact)
        ok=ok and good
        run.write("check",arm=a,d=d,stage=stage,same=same,exact=exact,narrow=narrow,
                  passed=good,**item)
    return ok


def point(run,api,functions,tensors,c,reference,smoke):
    n,h,r=c
    packs={d:pack(api,tensors,n,h,r,d) for d in WIDTHS}
    qidx,kidx=plan(h,r)
    run.write("input",q=qidx,k=kidx,reference=signature(reference),scale=SCALE,
              source=[signature(t[:n]) for t in tensors])
    direct={}
    for d,a in run.order(JOBS):
        packs[d][0].clear_suffix()
        observed=[]
        y=direct[label(d,a)]=capture(api,functions,packs,a,d,observed).clone()
        assert len(observed)==(2 if a in OLD else 1),observed
        run.write("launch",arm=a,d=d,meta=observed)
    funcs={label(d,a):partial(capture,api,functions,packs,a,d) for d,a in JOBS}
    graphs=run.capture(funcs,"whole",warm=1)
    assert len({v.data_ptr() for _,v in graphs.values()})==len(JOBS)
    valid=check(run,packs,graphs,"before",direct,reference,h)
    if valid and not smoke:
        run.bench({u:g for u,(g,_) in graphs.items()},"whole",blocks=BLOCKS,inner=1,prep="evict",warm=1)
    valid=check(run,packs,graphs,"after",direct,reference,h) and valid
    for d,(_,q,k,v) in packs.items():
        for old,x,stride in zip(tensors,(q,k,v),(h//16,h//(r*2),h//(r*2)),strict=True):
            assert torch.equal(x[:,::stride,:64],old[:n])
    return valid


@torch.no_grad()
def main(r,dest,smoke):
    with session(dest/f"geometry-{r}.jsonl.gz",seed(r),CODE) as run:
        api,functions,hashes=setup()
        tensors=[torch.randn((max(LENGTHS),h,64),dtype=torch.float16,device="cuda") for h in (16,2,2)]
        run.write("configuration",run=r,smoke=smoke,arms=ARMS,blocks=BLOCKS,
                  source=SOURCE,hashes=hashes,tf32=torch.backends.cuda.matmul.allow_tf32)
        refs={n:gold(*(t[:n] for t in tensors)) for n in LENGTHS}
        invalid=[]
        for j,c in enumerate(cases(r)):
            n,h,s=c
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            run.tags=dict(run=r,position=j,case=CELLS.index(c),length=n,heads=h,ratio=s,kv=h//s)
            start=sync_time()
            ok=point(run,api,functions,tensors,c,refs[n],smoke)
            sec=sync_time()-start
            if not ok:
                invalid.append(c)
            run.write("end",ok=ok,seconds=sec,bytes=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("8K",r,j+1,c,ok,round(sec,2),flush=True)
        print("Complete",r,"invalid",invalid,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"prompt_geometry")
    opt=cli.parse_args()
    assert not opt.smoke or opt.out.resolve()!=(RESULTS/"prompt_geometry").resolve()
    main(opt.run,opt.out,opt.smoke)
