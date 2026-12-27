"""Two-stage logical reduction and exact paired placement experiments."""
from argparse import ArgumentParser
from functools import partial
import gc
from pathlib import Path

import torch

from experiments.pilot.common import session,telemetry
from .build import HERE,RESULTS
from .logic import operators,FILES
from .parallel_design import PR,PARTS,VARIANTS,screen,scale,trace,workload

CODE=FILES+("parallel.py","parallel_design.py","PARALLEL.md","history_inputs.csv")


def reduce(fn,x,axis,parts):
    if parts==1:
        return fn(x,axis)
    view=x.unflatten(axis,(parts,x.shape[axis]//parts))
    assert view.is_contiguous() and view.data_ptr()==x.data_ptr()
    y=fn(view,axis+1)
    return fn(y,axis)


def call(ops,x,d,key):
    p=int(key[5:]) if key.startswith("split") else 1
    rev,fn=ops["new" if key=="aa" or p>1 else key]
    with rev.selected():
        return reduce(fn,x,d,p)


def verify(run,graphs,refs,phase):
    for tag,(fn,out) in graphs.items():
        fn()
        ref=refs[tag]
        ok=ref.dtype==out.dtype and torch.equal(out,ref)
        run.write("check",arm=tag,phase=phase,passed=bool(ok))


def factor(run,ops,r,spec,smoke):
    shape,d,i,n=(spec[k] for k in ("shape","axis","index","n"))
    seed=1_500_000_000+100_000_000*r+5000*PR+100*i
    names=["old","new","aa"]+["split"+str(k) for k in PARTS[i]]
    def source(j):
        torch.manual_seed(seed+j)
        return (torch.rand(*shape,device="cuda")<(.69/n)).to(torch.float16)
    slot=source(-1)
    run.write("plan",seed_first=seed,launches=[trace(spec["outer"],n,spec["inner"],p)
                                                for p in (1,*PARTS[i])])
    graphs=run.capture({k:partial(call,ops,slot,d,k) for k in names},"factor")
    for j in range(3 if smoke else 31):
        run.tags.update(block=j)
        slot.copy_(source(j))
        gold=torch.any(slot,d)
        if j<10:
            verify(run,graphs,dict.fromkeys(names,gold),"factor")
        run.write("input",seed_case=seed+j,hits=int(slot.count_nonzero()),unresolved=int((~gold).sum()))
        run.bench({k:z[0] for k,z in graphs.items()},"factor",blocks=1,prep="evict",warm=0)
    del run.tags["block"]


def place(x,pattern):
    o,n,w=x.shape
    assert w==128
    x.zero_()
    early,late=x[:,0,:],x[:,-1,:]
    early.fill_(1)
    if pattern=="packed":
        first=(o*128*7)//8
        outer,offset=divmod(first,128)
        early[outer+1:,:].zero_()
        late[outer+1:,:].fill_(1)
        early[outer,offset:].zero_()
        late[outer,offset:].fill_(1)
    else:
        assert pattern=="dispersed"
        early[:,7::8].zero_()
        late[:,7::8].fill_(1)
    assert int(x.count_nonzero())==128*o and int(late.count_nonzero())==16*o


def paired(run,ops,spec):
    o,n,w=(spec[k] for k in ("outer","n","inner"))
    coords=("packed","dispersed")
    xs={name:torch.empty((o,n,w),device="cuda",dtype=torch.float16) for name in run.order(coords)}
    calls,refs={},{}
    for name,x in xs.items():
        place(x,name)
        ref=torch.any(x,1)
        assert ref.all()
        run.write("layout",pattern=name,**workload(n,o,name))
        for arm in VARIANTS:
            key=name+"_"+arm
            refs[key]=ref
            calls[key]=partial(call,ops,x,1,arm)
    graphs=run.capture(calls,"placement")
    verify(run,graphs,refs,"placement")
    for mode in run.order(("evict","repeat")):
        run.bench({k:p[0] for k,p in graphs.items()},"placement",blocks=31,prep=mode)


@torch.inference_mode()
def main(args):
    seed=8809895+args.run*270
    path=args.out/f"grid-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/f) for f in CODE]) as run:
        meta,ops,hashes=operators(PR)
        run.tags=dict(pr=PR,run=args.run)
        run.write("configuration",meta=meta,hashes=hashes,smoke=args.smoke)
        for spec in run.order(list(screen())):
            run.tags=dict(pr=PR,run=args.run,**spec)
            print(run.tags,flush=True)
            factor(run,ops,args.run,spec,args.smoke)
            gc.collect()
            torch.cuda.empty_cache()
        for j,spec in run.order(list(enumerate(scale()))):
            if args.smoke and j not in (0,3,8):
                continue
            run.tags=dict(pr=PR,run=args.run,index=j,**spec)
            print(run.tags,flush=True)
            paired(run,ops,spec)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete",hw=telemetry(),peak=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"parallel")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
