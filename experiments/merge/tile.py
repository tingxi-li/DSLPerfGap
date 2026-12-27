"""Single-tile intervention in FlagGems RMSNorm. See TILE.md."""
import argparse
from functools import lru_cache,partial
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import torch
import triton

from experiments.pilot.common import session, telemetry
from .build import CACHE, HERE, RESULTS
from .fg_bench import compare
from .gems_loader import Revision
from .snapshots import history
from .tile_grid import API, FACT, MASK, VERSIONS, names, grid

EPS=1e-5
FILES=("TILE.md","tile.py","tile_grid.py","gems_loader.py","snapshots.py","history.csv",
       "fg_bench.py","locked.sh")


@lru_cache(maxsize=128)
def inspect(code,ir):
    with TemporaryDirectory() as td:
        path=Path(td)/"rms.cubin"
        path.write_bytes(code)
        info=subprocess.check_output(["cuobjdump","--dump-resource-usage",path],text=True)
        dump=subprocess.check_output(["cuobjdump","--dump-sass",path],text=True)
    reg,stack=re.search(r"REG:(\d+)\s+STACK:(\d+)",info).groups()
    ins=re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)\s",dump)
    sig,=[s for s in ir.splitlines() if "tt.func public @rms_norm_kernel" in s]
    attrs=[int(i) for i in re.findall(r"%arg(\d+): i32 \{tt.divisibility = 16",sig)]
    assert ins and sig.count("%arg")==8 and all(j in (4,5,6) for j in attrs),sig
    facts="".join(k for k,j in zip("yxn",(4,5,6)) if j in attrs)
    out=dict(cubin=sha256(code).hexdigest(),sass=sha256(dump.encode()).hexdigest(),
             signature=sha256(sig.encode()).hexdigest(),facts=facts,reg=int(reg),
             stack=int(stack),instructions=len(ins))
    for op in ("LDL","STL","LDG","STG"):
        items=[v for v in ins if v.split(".")[0]==op]
        out[op.lower()]=len(items)
        if op in ("LDG","STG"):
            out[op.lower()+"128"]=sum(".128" in v for v in items)
    return out


def launch_info(jit,block,omit,n):
    info=inspect(jit.asm["cubin"],jit.asm["ttir"])
    assert info["reg"]==jit.n_regs and jit.metadata.num_warps==4
    assert info["facts"]==("".join(k for k in "yxn" if k not in omit) if n%16==0 else "")
    return dict(**info,block=block,spills=jit.n_spills,omit=omit,warps=jit.metadata.num_warps)


def cell(run,m,center,d,source,compiled,x,w):
    n=center+d
    run.tags.update(m=m,center=center,offset=d,n=n)
    entries=names(d)
    y=torch.empty_like(x)
    inv=torch.empty(m,device=x.device,dtype=torch.float32)
    common=(y,inv,x,w,n,1,n,1,n,EPS)
    safe_x,safe_w=x.clone(),w.clone()
    gold=(x.float().square().mean(-1)+EPS).rsqrt()
    ref=((x.float()*gold.unsqueeze(1)*w.float()).to(x.dtype),gold)
    launches={}

    def call(name):
        if name in API:
            lib=source["new" if name=="new" else "old"]
            with lib.selected():
                return lib.mod.rms_norm_forward(x,[n],w,EPS)
        mul,omit=entries[name]
        block=mul*center
        assert block>=n
        jit=compiled[omit][m,](*common,block)
        if name not in launches:
            launches[name]=launch_info(jit,block,omit,n)
        return y,inv

    arms=[*API,*entries]
    graphs=run.capture({k:partial(call,k) for k in arms},"tile")
    # Verify the parent actually reached the exact binary used by this
    # intervention, including the normal API's dispatch and row strides.
    lib=source["old"].mod.rms_norm_kernel
    kid=lib.key(list(common[:-1]),[EPS],[triton.next_power_of_2(n)])
    actual=lib.kernel_cache[0][kid][0]
    out=launches["large" if d>0 else "small"]
    assert out["cubin"]==sha256(actual.asm["cubin"]).hexdigest()
    current=source["new"].mod
    if n<=4096:
        target=current.rms_norm_kernel.kernel_cache[0][kid]
        params={"tile":triton.next_power_of_2(n)}
    else:
        loop=current.rms_norm_loop_kernel
        target=loop.kernel_cache[0][loop.key([*common[:4],n],[EPS],[])]
        params={"tile":target[1]["TILE_N"]}
    run.write("launches",info=launches,api_parent=out["cubin"],new=dict(**params,
              cubin=sha256(target[0].asm["cubin"]).hexdigest(),warps=target[0].metadata.num_warps))
    parent=tuple(t.clone() for t in graphs["old"][1])

    def verify(when):
        checks={}
        for name,(fn,output) in graphs.items():
            for t in output:
                t.fill_(float("nan"))
            fn()
            checks[name]=dict(pair=compare(output,parent),ref=compare(output,ref))
        assert torch.equal(x,safe_x) and torch.equal(w,safe_w)
        run.write("check",stage=when,checks=checks,
                  valid=all(c["passed"] for a in checks.values() for c in a.values()))

    verify("pre")
    for prep in run.order(VERSIONS):
        run.bench({k:g[0] for k,g in graphs.items()},"tile",blocks=31,prep=prep)
    verify("post")
    print(m,center,d,"parent",out["reg"],out["spills"],flush=True)


@torch.inference_mode()
def main(args):
    seed=1909823+args.run*100000
    with session(args.out/f"grid-{args.run}.jsonl.gz",seed,[str(HERE/f) for f in FILES]) as run:
        record=history()[2308]
        versions={a:Revision(record,side,CACHE/"fg"/record[side])
                  for a,side in [("old","before"),("new","after")]}
        old=versions["old"].mod.rms_norm_kernel.fn
        compiled={mask:triton.jit(old.fn,do_not_specialize=["eps"],
                                   do_not_specialize_on_alignment=[FACT[k] for k in mask])
                  if mask else old for mask in MASK}
        torch.manual_seed(seed)
        x=torch.randn((128,32784),device="cuda",dtype=torch.float16)
        w=torch.randn(32784,device="cuda",dtype=torch.float16)
        run.tags=dict(run=args.run,pr=2308)
        run.write("configuration",smoke=args.smoke,revision=record)
        for m,center,d in run.order(list(grid(args.smoke))):
            cell(run,m,center,d,versions,compiled,x[:m,:center+d].contiguous(),w[:center+d])
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=int,required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"tile")
    main(cli.parse_args())
