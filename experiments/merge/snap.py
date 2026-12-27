"""O. A single operator, real CSR row lengths, grid and lane interventions."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch
import torch_geometric as pyg
from torch_geometric.index import ptr2index

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .driver_graph import launches
from .lanes import Restore,load as historical
from .snap_build import load
from .snap_design import FILL,GROUPS,PATH,PYG_INDEX,ROUNDS,counts,describe,seed,sequence
from .snap_grid import set_grid
from .snap_sources import digest

FILES=("snap.py","snap_grid.py","snap_sources.py","snap_sources.csv","snap_design.py",
       "snap_grid.csv","snap_build.py","snap_dispatch.cpp","SNAP.md","joint_block.py",
       "joint_design.py","driver_graph.py","lanes.py","lanes_frame.py","lanes_build.py",
       "lanes_revisions.csv","lanes_extract.py","aten_build.py")
TAG=-5531


def host(q):
    x=counts(q)
    assert all(q[k]==v for k,v in describe(x).items())
    expected=np.repeat(np.arange(q["n"],dtype="<i8"),x)
    return x,np.cumsum(x,dtype="<i8"),expected


def fill(run,q,ops,reg,x,a,ref,smoke):
    backing=torch.full((q["m"]+1024,),TAG,dtype=torch.long,device="cuda")
    y=backing[512:-512]
    pristine=x.clone(),a.clone()
    reset=partial(y.fill_,-1)
    calls={}
    for arm in FILL:
        if arm in GROUPS:
            calls[arm]=partial(reg.width,x,a,y,int(arm[5:]))
        else:
            calls[arm]=partial(ops["new" if arm.startswith("new") else "old"],y,x,a,[])
    graphs,nodes,changes={},{},{}

    def check(method,funcs):
        exact={}
        for k in run.order(FILL):
            reset()
            funcs[k]()
            exact[k]=torch.equal(y,ref)
        data=all(torch.equal(v,p) for v,p in zip((x,a),pristine,strict=True))
        bounds=bool((backing[:512]==TAG).all() and (backing[-512:]==TAG).all())
        run.write("quality",phase="fill",method=method,exact=exact,data=data,guards=bounds)
        assert all(exact.values()) and data and bounds

    check("warm",calls)
    for arm in run.order(FILL):
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        calls[arm]()
        g.capture_end()
        if arm in ("old_more","new_fewer"):
            native,chosen=(q["old_grid"],q["new_grid"])
            if arm=="new_fewer":
                native,chosen=chosen,native
            changes[arm]=set_grid(g,(x,a,y),native,chosen)
        g.instantiate()
        nodes[arm]=launches(g)
        graphs[arm]=g.replay
    run.write("setup",phase="fill",changes=changes,nodes=nodes)
    check("capture",graphs)
    if not smoke:
        scratch=run.scratch
        run.scratch=Restore(scratch,reset)
        try:
            run.bench(graphs,"fill",blocks=ROUNDS,prep="evict")
        finally:
            run.scratch=scratch
    check("end",graphs)


def ptr(run,q,reg,a,ref,smoke):
    n,m=q["n"],q["m"]
    pointer=torch.nn.functional.pad(a,(1,0))
    initial=pointer.clone()
    graphs,nodes,counts_,outputs={},{},{},{}
    def make(k):
        reg.arm(n,m,{"new":1,"stock":-1}.get(k,0))
        try:
            v=ptr2index(pointer,output_size=m)
        finally:
            counts_[k]=reg.disarm()
        assert counts_[k]==[1,1,int(k=="new"),1]
        return v

    def check(method):
        exact={}
        for k in run.order(PATH):
            if method=="warm":
                y=make(k)
            else:
                y=outputs[k]
                y.fill_(-1)
                graphs[k]()
            exact[k]=torch.equal(y,ref)
        data=torch.equal(initial,pointer)
        run.write("quality",phase="ptr",method=method,exact=exact,data=data,guards=None)
        assert all(exact.values()) and data

    check("warm")
    for k in run.order(PATH):
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        outputs[k]=make(k)
        g.capture_end()
        g.instantiate()
        nodes[k]=launches(g)
        graphs[k]=g.replay
    run.write("setup",phase="ptr",counts=counts_,nodes=nodes)
    check("capture")
    if not smoke:
        run.bench(graphs,"ptr",blocks=ROUNDS,prep="evict")
    check("end")


@torch.inference_mode()
def main(args):
    assert pyg.__version__=="2.7.0"
    assert digest(Path(pyg.index.__file__).read_bytes())==PYG_INDEX
    r=args.run
    builds,ops=historical(43354)
    info,reg=load()
    todo=sequence(r)
    with session(args.out/f"rows-{r}.jsonl.gz",seed(r),[HERE/x for x in FILES]) as run:
        run.write("configuration",pr=43354,run=r,smoke=args.smoke,pyg=pyg.__version__,
                  builds=builds,bridge=info)
        for i,q in enumerate(todo):
            run.tags=dict(run=r,index=q["index"],pos=i)
            start=sync_time()
            t=time.perf_counter()
            x,cs,ref=[torch.from_numpy(v).cuda() for v in host(q)]
            transfer=sync_time()-t
            phases=run.order(["fill","ptr"] if q["use_ptr"] else ["fill"])
            run.write("case",q=q,phases=phases,transfer=transfer)
            for phase in phases:
                if phase=="fill":
                    fill(run,q,ops,reg,x,cs,ref,args.smoke)
                else:
                    ptr(run,q,reg,cs,ref,args.smoke)
            del x,cs,ref
            run.write("finish",elapsed=sync_time()-start,hw=telemetry())
            if i%10==0:
                print("CSR",r,i+1,len(todo),q["name"],q["mode"],flush=True)
        run.tags={}
        run.write("complete",n=len(todo))
        print("Complete",r,len(todo))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"snap")
    main(p.parse_args())
