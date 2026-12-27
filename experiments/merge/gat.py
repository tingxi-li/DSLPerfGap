"""P. Unmodified PyG GATConv on real Cora requests with a scoped inner CUDA substitution."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch_geometric as pyg

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .gat_assets import validate
from .gat_design import arms,counters,phases,seed,sequence
from .gat_measure import eager,evaluate,invoke,isolate,trace
from .gat_model import data,model,project
from .lanes import load as historical
from .snap_build import load

FILES=("gat.py","gat_assets.py","gat_assets.csv","gat_design.py","gat_grid.csv","gat_measure.py",
       "gat_model.py","GAT.md","snap_dispatch.cpp","snap_build.py","driver_graph.py","lanes.py",
       "lanes_build.py","lanes_revisions.csv","lanes_frame.py","lanes_extract.py","aten_build.py",
       "snap_sources.py","pyg-requirements.txt")


def contextual(run,q,reg,phase,fn,v,index,cpu,smoke):
    records,ref=trace(fn,v)
    expected=counters(phase,"old")[0]
    assert len(records)==expected and all(z["same"] for z in records)
    if phase=="module":
        cpu_check=None
    else:
        cpu_check=evaluate(phase,ref.index_select(0,index),cpu)
    run.write("setup",phase=phase,trace=records,shape=list(ref.shape),cpu=cpu_check,
              counts={k:counters(phase,k) for k in arms(phase)})

    def check():
        return {k:evaluate(phase,invoke(reg,q,phase,k,fn),ref) for k in run.order(arms(phase))}

    pre=check()
    if not smoke:
        eager(run,q,reg,phase,fn)
    post=check()
    run.write("quality",phase=phase,pre=pre,post=post)
    return (cpu_check is None or cpu_check["valid"]) and all(v["valid"] for z in (pre,post) for v in z.values())


def case(run,q,base,cpu,model,reg,ops,smoke):
    torch.cuda.empty_cache()
    start=sync_time()
    meta,ix,a,degrees,target=project(q,base)
    assert all(q[k]==v for k,v in meta.items())
    n,m=q["n"],q["m"]
    v=torch.from_numpy(degrees).cuda()
    ptr=torch.nn.functional.pad(v.cumsum(0),(1,0))
    ij=torch.from_numpy(a).cuda()
    values=torch.ones(m,device="cuda",dtype=torch.float32)
    adj=torch.sparse_csr_tensor(ptr,ij[1],values,size=(n,n))
    coo=torch.sparse_coo_tensor(ij,values,size=(n,n),is_coalesced=True)
    # Validate topology once outside timing. Both use destination-major order.
    assert torch.equal(coo.indices(),ij) and torch.equal(ij[1],adj.col_indices())
    ids=torch.from_numpy(ix%2708)
    x=base[0].cuda().index_select(0,ids.cuda())
    index=torch.from_numpy(target).cuda()
    expected=cpu[ids[target]].cuda()
    count_ref=torch.from_numpy(np.repeat(np.arange(n,dtype="<i8"),degrees)).cuda()
    assert torch.equal(count_ref,ij[0])
    todo=run.order(phases(q))
    run.write("case",q=q,phases=todo,transfer=sync_time()-start)
    failures=[]
    for p in todo:
        if p in ("index","ptr"):
            ok=isolate(run,q,reg,ops,p,ptr,count_ref,smoke)
        else:
            if p=="module":
                fn=partial(model.blocks[0],model.input_proj(x),adj)
            else:
                fn=partial(model,x,adj if p=="csr" else coo)
            ok=contextual(run,q,reg,p,fn,v,index,expected,smoke)
            del fn
        if not ok:
            failures.append(p)
    run.write("finish",failures=failures,elapsed=sync_time()-start,hw=telemetry())
    return failures


@torch.inference_mode()
def main(args):
    r=args.run
    assets=validate()
    base=data()
    torch.set_num_threads(2)
    fn=model()
    x,y,edge,sub=base
    cpu=fn(x,torch.from_numpy(edge))
    predicted=cpu.argmax(1)
    valid=int((predicted[140:640]==y[140:640]).sum())
    test=int((predicted[sub]==y[sub]).sum())
    assert (valid,test)==(406,808)
    builds,ops=historical(43354)
    bridge,reg=load()
    todo=sequence(r)
    with session(args.out/f"cora-{r}.jsonl.gz",seed(r),[HERE/f for f in FILES]) as run:
        fn=fn.cuda()
        run.write("configuration",pr=43354,run=r,smoke=args.smoke,pyg=pyg.__version__,assets=assets,
                  builds=builds,bridge=bridge,validation=valid,test=test)
        failed=[]
        for pos,q in enumerate(todo):
            run.tags=dict(run=r,index=q["index"],pos=pos)
            bad=case(run,q,base,cpu,fn,reg,ops,args.smoke)
            if bad:
                failed.append(q["index"])
            print("GAT",r,pos,q["index"],q["n"],q["m"],bad,round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        run.tags={}
        run.write("complete",n=len(todo),failed=failed)
        print("Complete",r,len(todo),"invalid",failed)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--out",type=Path,default=RESULTS/"gat")
    main(p.parse_args())
