"""Run one fresh allocator process, with no shared or persistent system settings."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import ctypes
import os
import resource
import sys

from .nms_heap_plan import ARMS, BLOCKS, GUARDS, MODES, mask, policy, schedule, seed

PROTOCOL=("NMS_HEAP.md","nms_heap_plan.py","nms_heap.py","nms_runtime.py","nms_build.py",
          "nms_source.py","nms_design.py","nms_revisions.csv")


class Mallinfo2(ctypes.Structure):
    _fields_=[(k,ctypes.c_size_t) for k in ("arena","ordblks","smblks","hblks","hblkhd","usmblks",
                                            "fsmblks","uordblks","fordblks","keepcost")]


def libc():
    dll=ctypes.CDLL(None)
    dll.mallinfo2.argtypes=[]
    dll.mallinfo2.restype=Mallinfo2
    dll.malloc_trim.argtypes=[ctypes.c_size_t]
    dll.malloc_trim.restype=ctypes.c_int
    dll.gnu_get_libc_version.argtypes=[]
    dll.gnu_get_libc_version.restype=ctypes.c_char_p
    return dll


def faults():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def inspect(dll,fn,validate):
    torch.cuda.synchronize()
    start=faults()
    m=dll.mallinfo2()
    answer=fn()
    torch.cuda.synchronize()
    t=dll.mallinfo2()
    cost=faults()-start
    out=validate(answer)
    return dict(**out,faults=cost,maps=t.hblks-m.hblks,mapped=t.hblkhd-m.hblkhd)


def compare(run,dll,phase,funcs,validate,smoke):
    def check(when):
        obs={arm:inspect(dll,funcs[arm],validate) for arm in run.order(funcs)}
        run.write("check",phase=phase,moment=when,checks=obs,valid=all(t["exact"] for t in obs.values()))
    assert tuple(funcs)==ARMS[phase]
    check("before")
    peaks={k:peak(funcs[k]) for k in run.order(funcs)}
    run.write("memory",phase=phase,peak={k:t[0] for k,t in peaks.items()},
              allocated=max(q[1] for q in peaks.values()),hw=telemetry())
    wall(run,funcs,phase,3 if smoke else BLOCKS,1 if smoke else 3)
    check("after")


def op(run,dll,tables,n,geometry,smoke):
    index=torch.arange(n,dtype=torch.float32,device="cuda")
    left=index*2 if geometry=="disjoint" else torch.zeros_like(index)
    z=torch.zeros_like(index)
    boxes=torch.stack((left,z,left+1,z+1),1)
    scores=1.-index/32768.
    args=(boxes,scores,.7)
    expected=np.arange(n if geometry=="disjoint" else 1,dtype=np.int64)
    names=ARMS["op"]
    funcs=bind(table(tables,names),args)
    info=input_record(args,expected)
    reference=index_result(stock(args),expected)
    paths={k:trace(k,args,tables,expected) for k in names if not k.endswith("_aa")}
    run.write("input",info=info,paths=paths,reference=reference,hw=telemetry())
    if run.tags["mode"]!="native":
        dll.malloc_trim(0)
    compare(run,dll,"op",funcs,lambda y:index_result(y,expected),smoke)
    assert input_record(args,expected)==info
    assert index_result(stock(args),expected)==reference


def copy_case(run,dll,n,smoke):
    x=torch.full((n,(n+63)//64),17,dtype=torch.int64,device="cuda")
    buf=torch.zeros_like(x,device="cpu")
    assert not buf.is_pinned() and x.numel()*8==mask(n)
    def valid(y):
        assert y.device.type=="cpu" and x.dtype==y.dtype and x.shape==y.shape
        exact=y.eq(17).all().item()
        # Reset only after an out-of-band validation pass.
        if y.data_ptr()==buf.data_ptr():
            y.zero_()
        return dict(exact=exact,bytes=y.numel()*y.element_size(),pinned=y.is_pinned())
    if run.tags["mode"]!="native":
        dll.malloc_trim(0)
    compare(run,dll,"copy",dict(fresh=x.cpu,fresh_aa=x.cpu,reuse=partial(buf.copy_,x)),valid,smoke)


def main(args):
    out=args.out or RESULTS/"nms_heap"
    if args.smoke and out.resolve()==(RESULTS/"nms_heap").resolve():
        raise ValueError("Use a separate --out for the preflight")
    dll=libc()
    tables,builds=libraries()
    mode,r=args.mode,args.run
    with torch.inference_mode(),session(out/f"{mode}-{r}.jsonl.gz",seed(r),[HERE/f for f in PROTOCOL]) as run:
        run.tags=dict(smoke=args.smoke,run=r,mode=mode)
        run.write("libs",builds=builds,torchvision=torchvision.__version__,glibc=dll.gnu_get_libc_version().decode(),
                  tunables={k:os.environ[k] for k in GUARDS if k in os.environ},page=os.sysconf("SC_PAGE_SIZE"))
        for n,geometry in schedule(r,args.smoke):
            run.tags.update(n=n,geometry=geometry)
            op(run,dll,tables,n,geometry,args.smoke)
            copy_case(run,dll,n,args.smoke)
            run.write("end_input",hw=telemetry())
            print(mode,r,n,geometry,flush=True)
    print("Complete",mode,r,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--mode",required=True,choices=MODES)
    cli.add_argument("--run",type=int,required=True,choices=range(3))
    cli.add_argument("--out",type=Path)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    if any(k in os.environ for k in ("GLIBC_TUNABLES","LD_PRELOAD")):
        raise RuntimeError("Require a baseline glibc environment")
    current={k:os.environ[k] for k in GUARDS if k in os.environ}
    if current!=policy(args.mode):
        child=os.environ.copy()
        for k in GUARDS:
            child.pop(k,None)
        child.update(policy(args.mode))
        os.execve(sys.executable,[sys.executable,"-u","-m","experiments.merge.nms_heap",*sys.argv[1:]],child)
    import numpy as np
    import torch
    import torchvision
    from experiments.pilot.common import session,telemetry
    from .build import HERE,RESULTS
    from .nms_build import libraries
    from .nms_runtime import bind,index_result,input_record,peak,stock,table,trace,wall
    main(args)
