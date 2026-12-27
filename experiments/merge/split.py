"""Paired intervention on the merged INT8 reduction and the write shortcut."""
import argparse
from functools import partial
import gc
import hashlib
from pathlib import Path

from .build import HERE,CACHE,RESULTS
from .design import read
from .split_build import binary,VARIANTS,BASELINE,TASK
from .native_build import records

FILES=("split.py","split_build.py","SPLIT.md","native.csv","native_build.py","locked.sh")
ARMS=(*BASELINE,*VARIANTS,*TASK)
WIDTHS=(512,1023,1024,1025,1536,2048,4095,4096,4097,8192)
KINDS=("float32","float16","bfloat16")


def grid():
    cases=[(4096,w,0) for w in WIDTHS]
    cases.extend((t,w,d) for t,d in ((4096,1),(128,0)) for w in (1024,4096))
    return [dict(t=t,h=h,offset=d,dtype=dt) for t,h,d in cases for dt in KINDS]


def load():
    from experiments.pilot.common import load_py
    from experiments.pilot.assets import digest
    paths={k:CACHE/binary(k) for k in ARMS}
    hashes={k:digest(f) for k,f in paths.items()}
    assert hashes=={r["arm"]:r["binary"] for r in read(RESULTS/"split_binary.csv") if r["copy"]=="measured"}
    funcs={}
    for k,f in paths.items():
        module=load_py(f.stem,f)
        funcs[k]=module.dynamic_scaled_int8_quant if k in TASK else module.run
    funcs["aa"]=funcs["old"]
    return funcs,hashes


def cell(log,t,h,offset,dtype,inputs,funcs):
    import torch
    reference=inputs[:t,:h].contiguous()
    shadow=reference.float()
    x=torch.empty(t*h+offset,dtype=getattr(torch,dtype),device="cuda")[offset:].view(t,h)
    x.copy_(reference)
    assert torch.equal(shadow,x.float()) and (x.data_ptr()//x.element_size())%16==offset
    peak=shadow.abs().amax(-1,keepdim=True)
    divisor=torch.full_like(peak,127.)
    assert peak.min()>0
    expected=(shadow*(divisor/peak)).round().to(torch.int8)
    true_scale=peak/divisor
    jobs,outputs={},{}
    log.write("input",checksum=hashlib.sha256(reference.cpu().numpy().tobytes()).hexdigest(),
              residue=x.data_ptr()%64,enabled=int(offset==0 and h%16==0))
    for name,op in funcs.items():
        y=torch.empty(t*h+offset,dtype=torch.int8,device="cuda")[offset:].view(t,h)
        assert y.data_ptr()%16==offset
        s=torch.empty_like(peak)
        outputs[name]=(y,s)
        jobs[name]=partial(op,y,x,s,None)
    assert len({v.data_ptr() for pair in outputs.values() for v in pair})==2*len(jobs)
    graphs=log.capture(jobs,"quant")
    for n,(fn,_) in graphs.items():
        y,s=outputs[n]
        y.fill_(-128)
        s.fill_(float("nan"))
        fn()
    for n,(y,s) in outputs.items():
        raw_y,raw_s=outputs["old"]
        checks=dict(value=torch.equal(y,expected),scale=torch.equal(s,true_scale),
                    parent_value=torch.equal(y,raw_y),parent_scale=torch.equal(s,raw_s))
        log.write("check",arm=n,valid=all(checks.values()),**checks)
    for prep in log.order(("evict","repeat")):
        log.bench({k:r for k,(r,_) in graphs.items()},"quant",blocks=31,prep=prep)
    assert torch.equal(shadow,x.float())
    log.write("verified",immutable=True)


def main(args):
    import torch
    from experiments.pilot.common import session,telemetry
    seed=3097813+args.run
    dest=args.out/("grid-"+str(args.run)+".jsonl.gz")
    if args.smoke:
        assert args.out.resolve()!=(RESULTS/"split").resolve()
    with session(dest,seed,[str(HERE/x) for x in FILES]) as log,torch.inference_mode():
        funcs,hashes=load()
        log.tags=dict(pr=20331,run=args.run)
        log.write("configuration",metadata=records()[20331],binary=hashes,smoke=args.smoke)
        source=torch.randn((4096,max(WIDTHS)),device="cuda",dtype=torch.bfloat16)
        inputs=source.half()
        assert torch.equal(inputs,inputs.bfloat16().half()) and torch.isfinite(inputs).all()
        plan=list(enumerate(grid()))
        if args.smoke:
            plan=[plan[i] for i in (4,6,24,30,38)]
        for ix,c in log.order(plan):
            log.tags.update(index=ix,**c)
            cell(log,inputs=inputs,funcs=funcs,**c)
            print("done",log.tags,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        log.write("complete",hw=telemetry())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=(0,1,2))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"split")
    main(p.parse_args())
