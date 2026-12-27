"""K. Verify ATen historical CUDA forwards and time them in paired blocks."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .aten_build import MANIFEST,binary
from .aten_design import ARMS,PHASES,draw,seed,sequence,verify
from .aten_extract import SELECT,name
from .aten_frame import TIP,digest,revisions
from .build import HERE,RESULTS
from .design import read
from .ggml import launches

FILES=("aten.py","aten_build.py","aten_extract.py","aten_design.py","aten_frame.py","aten_evidence.py",
       "aten_examples.csv","aten_grid.csv","aten_revisions.csv","ATEN.md","ATEN_EXEC.md","design.py",
       "ggml.py","graph_nodes.py")
TYPES={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}
TOL={"fp32":(5e-5,2e-4),"fp16":(.002,.005),"bf16":(.01,.02)}
PAD=128
EPS=1e-5


def load(pr):
    assert torch.version.git_version==TIP
    current="".join(map(str,torch.cuda.get_device_capability()))
    records=[z for z in read(RESULTS/MANIFEST) if int(z["pr"])==pr]
    assert [z["side"] for z in records]==["old","new"]
    ops={}
    for z in records:
        side=z["side"]
        path=binary(pr,side)
        assert z["revision"]==revisions()[pr][side] and z["api"]==TIP and z["arch"]==current
        assert digest(path.read_bytes())==z["compiled"] and z["symbol"]==name(pr,side)
        torch.ops.load_library(path)
        ops[side]=getattr(torch.ops,z["symbol"]).run
    return records,ops


def make_inputs(q,run,device="cuda"):
    m,n,h=q["m"],q["n"],q["spatial"]
    dtype=TYPES[q["dtype"]]
    rng=torch.Generator(device=device).manual_seed(draw(q,run))
    sentinels=[]
    def move(x,off):
        length=x.numel()
        start=PAD+off
        buf=torch.full((length+start+PAD,),True if x.dtype==torch.bool else 25,
                       dtype=x.dtype,device=x.device)
        sentinels.extend((buf[:start],buf[start+length:]))
        value=buf[start:start+length].view(x.shape)
        value.copy_(x)
        return value
    def rand(shape,kind="normal"):
        fn=torch.randn if kind=="normal" else torch.rand
        return fn(shape,generator=rng,dtype=torch.float32,device=device)
    empty=torch.empty(0,dtype=dtype,device=device)
    w=b=empty
    if q["op"]=="group":
        assert m*n*h==q["size"]
        mp={1:(m,n),49:(m,n,7,7),196:(m,n,14,14)}
        shape=mp.get(h,(m,n,h))
        x=rand(shape,"uniform")
    else:
        x=rand((m,n))
    x=move(x.to(dtype),q["xoff"])
    if q["op"] in ("layer","group"):
        if q["values"]=="affine":
            w=1+rand((n,))*.25
            b=rand((n,))*.25
        else:
            w=torch.ones(n,dtype=dtype,device=device)
            b=torch.zeros_like(w)
        w=move(w.to(dtype),q["woff"])
        b=move(b.to(dtype),q["boff"])
    elif q["op"]=="masked":
        prob={"dense":1.,"sparse":.05,"standard":.75}[q["values"]]
        mask=rand((m,n),"uniform")<prob
        mask[:,0]=True
        w=move(mask,0)
    return [x,w,b],sentinels


def reference(q,inp):
    """Independent two-pass FP64 moments / max-shifted FP64 normalization."""
    x,w,b=inp
    z=x.double()
    if q["op"] in ("softmax","masked"):
        if q["op"]=="masked":
            z.masked_fill_(~w,-torch.inf)
        z.sub_(z.amax(dim=-1,keepdim=True)).exp_()
        z.div_(z.sum(dim=-1,keepdim=True))
        return [z]
    groups=q["groups"]
    flat=z.view(q["rows"],q["width"])
    mean=flat.mean(1)
    centered=flat-mean[:,None]
    scale=(centered.square().mean(1)+EPS).rsqrt()
    y=(centered*scale[:,None]).view_as(x)
    v=(1,-1,*([1]*(x.ndim-2)))
    y.mul_(w.double().view(v)).add_(b.double().view(v))
    shape=(q["m"],groups) if groups else (q["m"],)
    return [y,mean.view(shape),scale.view(shape)]


def test_output(tensors,ref,q):
    checks=[]
    for i,(y,z) in enumerate(zip(tensors,ref,strict=True)):
        dt=TYPES[q["dtype"]] if i==0 or q["op"]=="group" else torch.float32
        assert y.shape==z.shape and y.dtype==dt and y.is_contiguous()
        tol,rel=TOL[q["dtype"]]
        largest=bad=0
        fraction=0
        finite=True
        for label,target in zip(y.reshape(-1).split(2**22),z.reshape(-1).split(2**22),strict=True):
            diff=(label.double()-target).abs()
            limit=target.abs().mul(rel).add(tol)
            v=torch.stack((diff.amax(),(diff/limit).amax(),(diff>limit).sum().double())).tolist()
            finite=finite and all(isfinite(k) for k in v)
            largest=max(largest,v[0]) if finite else 0
            fraction=max(fraction,v[1]) if finite else 0
            bad+=int(v[2])
        checks.append(dict(valid=finite and not bad,finite=finite,max_abs=largest if finite else None,
                           max_fraction=fraction if finite else None,bad=bad,total=y.numel(),
                           ymod=y.data_ptr()%16,shape=list(y.shape),dtype=str(y.dtype)))
    return checks


def fingerprint(t):
    h=sha256()
    for chunk in t.flatten().split(2**23):
        h.update(chunk.view(torch.uint8).cpu().numpy().data)
    return h.hexdigest()


def same(a,b):
    return all(torch.equal(u,v) for u,v in zip(a,b,strict=True))


def case(run,q,r,ops,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    inp,guards=make_inputs(q,r)
    copies=[x.clone() for x in inp]
    ref=reference(q,inp)
    layout=[x.data_ptr()%32 for x in inp]
    assert layout==[q[k]*x.element_size()%32 for k,x in zip(("xoff","woff","boff"),inp,strict=True)]
    assert len({x.data_ptr() for x in inp if x.numel()})==sum(x.numel()>0 for x in inp)
    run.write("case",params=q,draw=draw(q,r),layout=layout,hashes=[fingerprint(x) for x in inp])
    calls={a:partial(ops["old" if a=="aa" else a],*inp,q["groups"],EPS) for a in ARMS}
    initial={a:calls[a]() for a in run.order(ARMS)}
    checks={a:test_output(y,ref,q) for a,y in initial.items()}
    independent=same(initial["old"],initial["aa"])
    good=independent and all(v["valid"] for z in checks.values() for v in z)
    run.write("reference",checks=checks,aa_equal=independent,same=same(initial["old"],initial["new"]),
              valid=good)
    assert all(x["ymod"]==0 for values in checks.values() for x in values)
    del ref

    def check(values,stage):
        stable={a:same(t,initial[a]) for a,t in values.items()}
        intact=same(inp,copies)
        intact_guards=all(bool(torch.all(g==(True if g.dtype==torch.bool else 25))) for g in guards)
        v=all(stable.values()) and intact and intact_guards
        run.write("check",stage=stage,equal=stable,valid=v,intact=intact,guards=intact_guards)
        return v

    if not check(initial,"initial") or not good:
        run.write("finish",valid=False,elapsed=sync_time()-start,hw=telemetry())
        return False
    nodes,held,graphs={}, {}, {}
    for arm in run.order(ARMS):
        call=calls[arm]
        for _ in range(3):
            call()
        sync_time()
        graph=torch.cuda.CUDAGraph(keep_graph=True)
        graph.capture_begin()
        held[arm]=call()
        graph.capture_end()
        graph.instantiate()
        nodes[arm]=launches(graph)
        graphs[arm]=graph.replay
        for output in held[arm]:
            output.fill_(torch.nan)
        graph.replay()
    modes=run.order(PHASES)
    assert nodes["old"]==nodes["aa"]
    run.write("setup",nodes=nodes,modes=modes)
    ok=check(held,"capture")
    current={}
    def forward(arm):
        current[arm]=calls[arm]()
    for mode in modes:
        if not ok:
            break
        capture=mode=="graph"
        values=held if capture else current
        fns=graphs if capture else {a:partial(forward,a) for a in ARMS}
        if capture:
            for ys in held.values():
                for y in ys:
                    y.fill_(torch.nan)
        if smoke:
            for a in run.order(ARMS):
                fns[a]()
        else:
            run.bench(fns,mode,blocks=31,prep="evict")
        ok=check(values,mode)
    run.write("finish",valid=ok,elapsed=sync_time()-start,hw=telemetry())
    return ok


def main(args):
    p=args.pr
    r=args.run
    verify()
    records,ops=load(p)
    with session(args.out/f"{p}-{r}.jsonl.gz",seed(p,r),[HERE/s for s in FILES]) as run:
        rows=sequence(p,r)
        run.write("configuration",pr=p,run=r,smoke=args.smoke,builds=records,eps=EPS,tolerance=TOL,
                  shared=getattr(torch.cuda.get_device_properties(0),"shared_memory_per_block",None))
        failures=[]
        for pos,q in enumerate(rows):
            run.tags=dict(pr=p,index=q["index"],run=r,position=pos)
            if not case(run,q,r,ops,args.smoke):
                failures.append(q["index"])
            if pos%20==0:
                print(p,r,pos+1,len(rows),failures,flush=True)
        run.tags={}
        run.write("complete",n=len(rows),failures=failures)
        print("Complete",p,r,len(rows),failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,required=True,choices=SELECT)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"aten")
    main(parser.parse_args())
