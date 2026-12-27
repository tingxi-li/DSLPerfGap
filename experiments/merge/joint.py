"""K4. Matched inputs across two repositories, exact CUDA graph dispatch intervention."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .aten import EPS,TOL,TYPES,fingerprint,load,make_inputs,reference,same,test_output
from .build import HERE,RESULTS
from .driver_graph import launches
from .group import OLD,NEW,instrument,load_api
from .joint_design import ARMS,K,LG,PHASES,PT,draw,kgrid,order,seed,verify
from .joint_block import replace

FILES=("joint.py","joint_block.py","joint_design.py","joint_grid.csv","JOINT.md","driver_graph.py",
       "aten.py","aten_design.py","aten_grid.csv","aten_build.py","aten_extract.py","group.py")


def tensors(q,r):
    if q["parent"]>=0:
        inp,guards=make_inputs(kgrid(K)[q["parent"]],r)
        return inp,guards,fingerprint(inp[0])
    gen=torch.Generator(device="cuda").manual_seed(draw(q,r))
    m,n,h=q["m"],q["n"],q["spatial"]
    dtype=TYPES[q["dtype"]]
    guards=[]
    def protect(v):
        raw=v.new_full((v.numel()+256,),23)
        guards.extend([raw[:128],raw[-128:]])
        return raw[128:-128].view_as(v).copy_(v)
    full=torch.randn(m,n,q["boundary"]//q["per_group"]+1,device="cuda",generator=gen).to(dtype)
    x=protect(full[:,:,:h])
    w=protect((1+.25*torch.randn(n,device="cuda",generator=gen)).to(dtype))
    b=protect((.25*torch.randn(n,device="cuda",generator=gen)).to(dtype))
    assert torch.equal(x,full[:,:,:h]) and x.is_contiguous()
    return [x,w,b],guards,fingerprint(full)


def case(run,q,r,ops,fns,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    inp,guards,raw=tensors(q,r)
    clean=[v.clone() for v in inp+guards]
    x,w,b=inp
    ref=reference(q,inp)
    n,g=q["n"],q["groups"]
    run.write("case",draw=draw(q,r),params=q,full=raw,source=[fingerprint(v) for v in inp])
    calls={a:partial(ops["old" if a in ("old","aa") else "new"],x,w,b,g,EPS) for a in PT}
    log={}
    def run_l(fn):
        y,_,mu,inv,_=fn(x,n,g,w,b,EPS)
        return [y,mu,inv]
    for a in LG:
        fn,log[a]=instrument(fns["old" if a in ("l_old","l_aa") else "new"],
                             {"l_base":q["boundary"],"l_double":2*q["boundary"]}.get(a))
        calls[a]=partial(run_l,fn)
    graphs,initial,outputs,nodes,edits={},{},{},{},{}
    for a in run.order(ARMS):
        for _ in range(3):
            calls[a]()
        sync_time()
        gr=torch.cuda.CUDAGraph(keep_graph=True)
        gr.capture_begin()
        outputs[a]=calls[a]()
        gr.capture_end()
        if a in PT[3:]:
            _,mu,inv=outputs[a]
            edits[a]=replace(gr,x,mu,inv,q["width"],EPS,int(a[1:]))
        gr.instantiate()
        nodes[a]=launches(gr)
        for y in outputs[a]:
            y.fill_(torch.nan)
        graphs[a]=gr.replay
        graphs[a]()
        initial[a]=[v.clone() for v in outputs[a]]
    phases=run.order(PHASES)
    run.write("setup",nodes=nodes,edits=edits,triton={a:v.meta for a,v in log.items()},phases=phases)
    checks={a:test_output(t,ref,q) for a,t in initial.items()}
    del ref
    placebo={"aa":"old","l_aa":"l_old","b"+str(q["bx"]):"new",
             "l_base" if q["shift"]<=0 else "l_double":"l_new"}
    exact={a:same(initial[a],initial[v]) for a,v in placebo.items()}
    numerics={a:all(t["valid"] for t in v) for a,v in checks.items()}
    run.write("reference",checks=checks,control=exact,passed=numerics)

    def check(stage):
        intact=same(clean,inp+guards)
        ok={a:same(v,initial[a]) for a,v in outputs.items()}
        run.write("check",stage=stage,intact=intact,exact=ok)
        assert intact and all(ok.values()) and all(exact.values())

    check("capture")
    for phase in phases:
        for a in ARMS:
            for y in outputs[a]:
                y.fill_(torch.nan)
        if smoke:
            for a in run.order(graphs):
                graphs[a]()
        else:
            run.bench(graphs,phase,blocks=31,prep=phase,inner=PHASES[phase])
        check(phase)
    bad=[a for a in ARMS if not numerics[a]]
    run.write("finish",bad=bad,elapsed=sync_time()-start,hw=telemetry())
    return bad


@torch.no_grad()
def main(args):
    verify()
    r=args.run
    builds,ops=load(K)
    with session(args.out/f"joint-{r}.jsonl.gz",seed(r),[HERE/f for f in FILES]) as run:
        fns,_,hashes=load_api()
        run.write("configuration",run=r,smoke=args.smoke,builds=builds,before=OLD,after=NEW,
                  hashes=hashes,eps=EPS,tolerance=TOL)
        rows=order(r)
        failures=[]
        for pos,q in enumerate(rows):
            run.tags=dict(index=q["index"],position=pos,run=r)
            bad=case(run,q,r,ops,fns,args.smoke)
            if bad:
                failures.append(q["index"])
            if pos%10==0:
                print(r,pos+1,len(rows),len(failures),flush=True)
        run.tags={}
        run.write("complete",n=len(rows),failures=failures)
        print("K4 complete",r,len(rows),len(failures))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULTS/"joint")
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
