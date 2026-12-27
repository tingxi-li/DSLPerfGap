"""O2. Same buffers, binaries and grid. Permute the locations of a fixed number of equal runs."""
from argparse import ArgumentParser
import ctypes as C
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .driver_graph import ParametersV2,checked,driver,launches
from .joint_block import args as arguments
from .lanes import load
from .packing_design import ARMS,N,PATTERNS,ROUNDS,pack,profiles,seed,sequence

FILES=("packing.py","packing_design.py","PACKING.md","driver_graph.py","lanes.py","lanes_build.py",
       "joint_block.py","joint_design.py","lanes_frame.py","lanes_extract.py","lanes_revisions.csv","aten_build.py")
TAG=-8991


def bench(run,events,load_pattern,ops):
    plan=[[(ph,k) for ph in run.order(PATTERNS) for k in run.order(ARMS)] for _ in range(ROUNDS)]
    start=sync_time()
    torch.cuda._sleep(10000000)
    for i,(ph,k) in enumerate(item for row in plan for item in row):
        load_pattern(ph)
        run.scratch.fill_(i%251)
        a,b=events[i]
        a.record()
        ops[k]()
        b.record()
    duration=sync_time()-start
    samples={ph:{k:[] for k in ARMS} for ph in PATTERNS}
    for i,(ph,k) in enumerate(item for row in plan for item in row):
        a,b=events[i]
        samples[ph][k].append(round(a.elapsed_time(b)*1000,6))
    run.write("time",order=plan,samples=samples,prep="evict",wall_s=duration,hw=telemetry())


def identity(graph,x,prefix,y):
    d=driver()
    count=C.c_size_t(1)
    nodes=(C.c_void_p*1)()
    checked(d.cuGraphGetNodes,graph.raw_cuda_graph(),nodes,C.byref(count))
    assert count.value==1
    p=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,nodes[0],C.byref(p))
    assert p.func or p.kern
    values=arguments(p,(C.c_void_p,C.c_void_p,C.c_void_p,C.c_int64))
    assert values==[x.data_ptr(),prefix.data_ptr(),y.data_ptr(),N]
    return (p.func,p.kern)


def setup(run,x,prefix,y,ops):
    api={k:partial(ops["old" if k=="aa" else k],y,x,prefix,[]) for k in ARMS}
    graphs={}
    nodes={}
    keys={}
    for k in run.order(ARMS):
        for _ in range(3):
            api[k]()
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        api[k]()
        g.capture_end()
        g.instantiate()
        graphs[k]=g.replay
        nodes[k]=launches(g)
        keys[k]=identity(g,x,prefix,y)
    assert keys["old"]==keys["aa"]!=keys["new"]
    same_as_old={k:keys[k]==keys["old"] for k in ARMS}
    run.write("setup",nodes=nodes,same_as_old=same_as_old,checked_arguments=4,alignment=[v.data_ptr()%256 for v in (x,prefix,y)])
    return graphs


def observe(run,q,ops,events,smoke):
    start=sync_time()
    facts=profiles(q)
    run.write("case",q=q,assignments=facts)
    m=q["length"]
    x=torch.empty(N,dtype=torch.long,device="cuda")
    prefix=torch.empty_like(x)
    whole=torch.full((m+1024,),TAG,dtype=torch.long,device="cuda")
    y=whole[512:-512]
    inputs={}
    for key in PATTERNS:
        v=pack(q,key)
        sums=v.cumsum()
        assert sums[-1]==m and v.min()>=0
        ref=np.repeat(np.arange(N,dtype="<i8"),v)
        inputs[key]=[torch.from_numpy(a).cuda() for a in (v,sums,ref)]

    def prepare(key):
        x.copy_(inputs[key][0])
        prefix.copy_(inputs[key][1])
        y.fill_(-1)

    def check(when):
        checks={}
        for which in run.order(PATTERNS):
            for k in run.order(ARMS):
                prepare(which)
                graphs[k]()
                true=inputs[which]
                signals=[torch.equal(y,true[2]),torch.equal(x,true[0]),torch.equal(prefix,true[1]),
                         bool((whole[:512]==TAG).all()),bool((whole[-512:]==TAG).all())]
                checks[which+"/"+k]=signals
        run.write("check",when=when,checks=checks)
        assert all(all(s) for s in checks.values())

    prepare(PATTERNS[0])
    graphs=setup(run,x,prefix,y,ops)
    check("before")
    if not smoke:
        bench(run,events,prepare,graphs)
    check("after")
    run.write("finish",elapsed=sync_time()-start,hw=telemetry())


@torch.inference_mode()
def main(args):
    r=args.run
    builds,ops=load(43354)
    todo=sequence(r)
    with session(args.out/f"masks-{r}.jsonl.gz",seed(r),[HERE/x for x in FILES]) as run:
        run.write("configuration",pr=43354,builds=builds,run=r,smoke=args.smoke)
        events=[]
        for _ in range(ROUNDS*len(PATTERNS)*len(ARMS)):
            pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
            for v in pair:
                v.record()
            events.append(pair)
        for i,q in enumerate(todo):
            run.tags=dict(run=r,index=q["index"],pos=i)
            observe(run,q,ops,events,args.smoke)
            print("Packing",r,i,q["m"],q["d"],flush=True)
        run.tags={}
        run.write("complete",n=len(todo))
        print("Complete",r,len(todo),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"packing")
    main(p.parse_args())
