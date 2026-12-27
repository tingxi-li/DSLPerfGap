"""M2a. Same-shape launch intervention for the SM80 prefill optimization."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .flash_tiles_design import ARM,BLOCKS,GEOMETRY,PHASES,PR,seed,sequence
from .lm import capture
from .lm_extract import load
from .lm_inputs import Task,attention_reference,compare_real,lengths,signature

FILES=("flash_tiles.py","flash_tiles_design.py","flash_tiles_grid.csv","FLASH_TILES.md",
       "lm_inputs.py","lm_extract.py","lm_frame.py","lm_design.py","lm_modules.csv","lm_pairs.csv",
       "lm.py","driver_graph.py")
TARGET="_flash_prefill_fwd_kernel"


def get_functions():
    loaded={k:load(PR,k) for k in ("old","new")}
    o,n=loaded["old"][2],loaded["new"][2]
    funcs={"old":o,"new":n,"aa":o}
    for key,(bn,w,s) in ARM.items():
        if key not in funcs:
            env=n.__globals__.copy()
            env["_kernel_meta_sm8x"]=lambda d,shared,b=bn,v=w,t=s:(128,b,v,t)
            funcs[key]=FunctionType(n.__code__,env,n.__name__,n.__defaults__,n.__closure__)
    for key,f in funcs.items():
        for d in (64,128):
            original=f.__globals__["_kernel_meta_sm8x"]
            m,b,w,s=original(d) if f is o else original(d,False)
            assert (min(m,128),b,w,s)==(128,*ARM[key])
    return {k:z[0] for k,z in loaded.items()},funcs


class Record:
    def __init__(self,op):
        self.op=op
        self.log=[]

    def __getitem__(self,grid):
        def fire(*a,**kw):
            compiled=self.op[grid](*a,**kw)
            meta=compiled.metadata
            v={k:kw[k] for k in ("BLOCK_M","BLOCK_N","num_warps","num_stages","causal","shared_kv")}
            assert (meta.num_warps,meta.num_stages)==(v["num_warps"],v["num_stages"])
            v.update(cubin=sha256(compiled.asm["cubin"]).hexdigest(),smem=meta.shared,
                     regs=compiled.n_regs,spills=compiled.n_spills)
            self.log.append(v)
            return compiled
        return fire


class Tensors(Task):
    def __init__(self,q,r,pools):
        self.pools=pools
        super().__init__(q,r)

    def make_prefill(self):
        x=self.x
        q=self.q
        m,nt,cap=q["q"],q["total"],q["capacity"]
        a,b,c=self.pools
        z=a[:m]
        self.ref=(attention_reference(z,b[:nt],c[:nt],x),)
        self.compare=partial(compare_real,reference=self.ref,dtype=x.dtype)
        self.mutable=(self.out(self.ref[0].shape),)
        # Clone both physical buffers even for the dense control.
        def physical(v):
            buf=v.new_full((x.kv,cap,x.dim),17.)
            buf[:,:nt].copy_(v[:nt].transpose(0,1))
            return buf
        self.args=(z,physical(b),physical(c),self.mutable[0],*lengths(x,self.where))
        self.kw=dict(kv_layout=x.layout,max_seqlen=m,causal=bool(x.causal))
        self.meta.update(reference=signature(self.ref),logical=signature((z,b[:nt],c[:nt])),
                         prefix=signature((z[:-1],b[:nt-1],c[:nt-1])))


def one(run,q,r,ops,pools,smoke):
    t0=sync_time()
    task=Tensors(q,r,pools)
    graphs,nodes,compiler,want,checks={},{},{},{},{}
    for key in run.order(ARM):
        task.reset()
        f=ops[key]
        tap=Record(f.__globals__[TARGET])
        with patch.dict(f.__globals__,{TARGET:tap}):
            ans=task.call(f)
        compiler[key],=tap.log
        checks[key]=task.compare(ans)
        want[key]=ans[0].clone()
        for _ in range(3):
            task.call(f)
        graphs[key],nodes[key]=capture(partial(task.call,f))
    assert torch.equal(want["old"],want["aa"])
    modes=run.order(PHASES)
    run.write("case",params=q,meta=task.meta,compiler=compiler,nodes=nodes,modes=modes,
              checks=checks,setup=sync_time()-t0)
    def check(stage):
        eq={}
        for key in run.order(ARM):
            task.reset()
            result,=graphs[key]()
            eq[key]=torch.equal(result,want[key])
        ok=task.intact() and all(eq.values())
        run.write("replay",stage=stage,exact=eq,valid=ok)
        assert ok
    check("capture")
    if not smoke:
        for mode in modes:
            run.bench(graphs,mode,blocks=BLOCKS,inner=PHASES[mode],prep="repeat" if mode=="series" else "evict")
            check(mode)
    run.write("finish",elapsed=sync_time()-t0,outputs={k:signature((z,)) for k,z in want.items()},hw=telemetry())
    return [k for k in ARM if not checks[k]["valid"]]


@torch.inference_mode()
def main(a):
    r=a.run
    with session(a.out/f"tiles-{r}.jsonl.gz",seed(r),[HERE/k for k in FILES]) as run:
        source,ops=get_functions()
        g=torch.Generator(device="cuda").manual_seed(seed(r))
        pools={k:tuple(torch.randn((n,j,d),device="cuda",dtype=torch.float16,generator=g)*.5
                       for n,j in ((4096,h),(8320,kv),(8320,kv))) for k,(h,kv,d) in GEOMETRY.items()}
        cases=sequence(r)
        run.write("configuration",source=source,run=r,smoke=a.smoke,arms=ARM,
                  pool={k:signature(p) for k,p in pools.items()})
        failures=[]
        for pos,q in enumerate(cases):
            run.tags=dict(index=q["index"],position=pos,run=r)
            print(pos,r,q["family"],q["q"],q["past"],q["mode"],flush=True)
            for key in one(run,q,r,ops,pools[q["family"]],a.smoke):
                failures.append([q["index"],key])
        run.tags={}
        run.write("complete",n=len(cases),failures=failures)
        print("Complete",r,len(cases),len(failures))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--run",type=int,choices=range(3),required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"flash_tiles")
    main(parser.parse_args())
