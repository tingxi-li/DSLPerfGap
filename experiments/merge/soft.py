"""K3a. Test dispatch interventions in the original ATen CUDA forward paths."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .aten import TYPES,fingerprint,load as plain,reference,test_output
from .build import HERE,RESULTS
from .design import read
from .driver_graph import launches
from .soft_build import FIRST,NEXT,MANIFEST,SECTIONS,binary,digest,symbol
from .soft_design import ARMS,MODES,PHASES,draw,seed,sequence,verify

FILES=("soft.py","soft_design.py","soft_build.py","soft_grid.csv","SOFT.md","SOFT_CUTOFF.md",
       "aten.py","aten_design.py","aten_build.py","aten_frame.py","aten_extract.py",
       "driver_graph.py","design.py")
L1={"fp32":.00002,"fp16":.002,"bf16":.01}


def load(p):
    originals,endpoints=plain(p)
    rows=[x for x in read(RESULTS/MANIFEST) if int(x["pr"])==p]
    handles={}
    for row in rows:
        side=row["side"]
        meta,=[t for t in originals if t["side"]==side]
        assert row["parent"]==meta["compiled"] and row["before"]==meta["adapted"]
        assert row["arch"]==meta["arch"] and row["api"]==meta["api"]
        assert digest(binary(p,side).read_bytes())==row["compiled"]
        torch.ops.load_library(binary(p,side))
        handles[side]=getattr(torch.ops,symbol(p,side)).run
    definitions={a:(endpoints["old" if a=="aa" else a],0) for a in ("old","aa","new")}
    for a,(s,flag) in MODES[p].items():
        definitions[a]=(handles[s],flag)
    assert tuple(definitions)==ARMS[p]
    return originals+rows,definitions


def apply(arm,x,empty):
    fn,flag=arm
    return fn(x,empty,empty,flag,0.)[0]


def inspect_output(y,ref,q):
    test,=test_output([y],ref,q)
    l1=(y.double()-ref[0]).abs().sum(-1).max().item()
    test["l1"]=l1 if test["finite"] else None
    test["valid"]&=bool(l1<=L1[q["dtype"]])
    return test


def case(run,q,r,ops,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    gen=torch.Generator(device="cuda").manual_seed(draw(q,r))
    x=torch.randn((q["m"],q["n"]),device="cuda",generator=gen).to(TYPES[q["dtype"]])
    guards=[]
    offset=q["xoff"]
    if offset:
        backing=x.new_full((x.numel()+offset+128,),17.)
        guards.extend([backing[:offset],backing[-128:]])
        x=backing[offset:-128].view_as(x).copy_(x)
    assert x.data_ptr()%16==offset*x.element_size()
    clean=x.clone()
    ref=reference(q,(x,None,None))
    empty=x.new_empty(0)
    run.write("case",params=q,draw=draw(q,r),source=fingerprint(x),xmod=x.data_ptr()%16)
    calls={a:partial(apply,v,x,empty) for a,v in ops.items()}
    initial={a:calls[a]() for a in run.order(calls)}
    quality={a:inspect_output(y,ref,q) for a,y in initial.items()}
    del ref
    control=all(torch.equal(initial[a],initial[b]) for a,b in
                (("old","aa"),("old","o0"),("new","n0")) if b in initial)
    valid=control and all(t["valid"] for t in quality.values())
    run.write("reference",checks=quality,control=control,valid=valid)

    def check(values,stage):
        ok={a:torch.equal(y,initial[a]) for a,y in values.items()}
        intact=torch.equal(x,clean) and all(bool((g==17).all()) for g in guards)
        state=intact and all(ok.values())
        run.write("check",stage=stage,exact=ok,intact=intact,valid=state)
        return state

    if check(initial,"initial") and valid:
        graphs,outputs,nodes={},{},{}
        for a in run.order(calls):
            for _ in range(3):
                calls[a]()
            sync_time()
            g=torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            outputs[a]=calls[a]()
            g.capture_end()
            g.instantiate()
            nodes[a]=launches(g)
            outputs[a].fill_(torch.nan)
            graphs[a]=g.replay
            graphs[a]()
        phases=run.order(PHASES)
        assert nodes["aa"]==nodes["old"]
        run.write("setup",nodes=nodes,phases=phases)
        valid=check(outputs,"capture")
        for phase in phases:
            if not valid:
                break
            for y in outputs.values():
                y.fill_(torch.nan)
            if smoke:
                for a in run.order(graphs):
                    graphs[a]()
            else:
                run.bench(graphs,phase,blocks=31,prep=phase)
            valid=check(outputs,phase)
    else:
        valid=False
    run.write("finish",valid=valid,elapsed=sync_time()-start,hw=telemetry())
    return valid


@torch.no_grad()
def main(args):
    verify()
    p,r=args.pr,args.run
    builds,ops=load(p)
    rows=sequence(p,r)
    with session(args.out/f"{p}-{r}.jsonl.gz",seed(p,r),[HERE/f for f in FILES]) as run:
        run.write("configuration",pr=p,run=r,smoke=args.smoke,builds=builds,
                  sections=digest((RESULTS/SECTIONS).read_bytes()),l1=L1)
        failures=[]
        for pos,q in enumerate(rows):
            run.tags=dict(pr=p,index=q["index"],run=r,position=pos)
            if not case(run,q,r,ops,args.smoke):
                failures.append(q["index"])
            if pos%10==0:
                print(p,r,pos+1,len(rows),failures,flush=True)
        run.tags={}
        run.write("complete",n=len(rows),failures=failures)
        print("Complete",p,r,len(rows),failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,choices=(FIRST,NEXT),required=True)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"soft")
    main(parser.parse_args())
