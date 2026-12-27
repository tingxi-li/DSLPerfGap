"""Re-run three pinned Paddle changes with interventions on the host dispatch decisions."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path
import ctypes as ct

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import BASE,FILES,FW,bind,dnn,manifest,stamp,submit
from .framework_data import guard,result,tensors
from .fw_dispatch_build import PRS,VARIANT,manifest as variants
from .fw_dispatch_design import ARMS,KNOBS,PHASES,knob,order,seed,value_seed,verify
from .fw_dispatch_nodes import inspect
from .fw_variant_load import library

ROOT=RESULTS/"fw_dispatch"
CODE=FILES+("fw_dispatch.py","fw_dispatch_build.py","fw_dispatch_design.py","fw_dispatch_nodes.py",
            "fw_dispatch_grid.csv","FW_DISPATCH.md","burst.py","burst_design.py","framework_check.py",
            "fw_variant.py","fw_variant_load.py")


def max_threads():
    n=ct.c_int()
    # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, current device after context creation
    status=ct.CDLL("libcuda.so.1").cuDeviceGetAttribute(ct.byref(n),39,torch.cuda.current_device())
    assert not status and n.value>0
    return n.value


def evaluate(run,c,stream,handle,sms,threads,smoke):
    start=sync_time()
    p=c["pr"]
    original,gold,aux=tensors(c)
    guards=[]
    inputs={k:guard(t,guards).copy_(t) for k,t in original.items()}
    outs,temps,direct=bind(c,inputs,gold,guards,stream,handle)
    digest=sha256(inputs["x"].flatten().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
    addr=outs["new"]["y"].data_ptr()
    dll=library(VARIANT,p,"new")
    for a in KNOBS[p]:
        params=FW.from_buffer_copy(direct["new"].args[1])
        params.flags=knob(c,a)
        assert params.y==addr and params.x==inputs["x"].data_ptr()
        direct[a]=partial(submit,dll.fw_launch,params)
        outs[a]=outs["new"]
    assert set(direct)==set(ARMS[p])

    def safe():
        return all(torch.equal(t,original[k]) for k,t in inputs.items()) and all(
            bool((torch.cat([g for g in guards if g.dtype==dt])==25).all())
            for dt in sorted({s.dtype for s in guards},key=str))

    def poison(a):
        for t in outs[a].values():
            t.fill_(torch.nan if t.is_floating_point() else -128)

    def check(label,funcs,terminal=False):
        ends={a:result(c,outs[a],gold,aux) for a in BASE} if terminal else {}
        q={}
        twin=None
        same=None
        for a in run.order(ARMS[p]):
            poison(a)
            funcs[a]()
            q[a]=result(c,outs[a],gold,aux)
            if a in ("new","twin"):
                if twin is None:
                    twin={k:t.clone() for k,t in outs[a].items()}
                else:
                    same=all(torch.equal(t,twin[k]) for k,t in outs[a].items())
        aa=all(torch.equal(t,outs["aa"][k]) for k,t in outs["old"].items())
        intact=safe()
        valid=all(t["valid"] for t in (*q.values(),*ends.values())) and aa and same and intact
        run.write("check",stage=label,quality=q,terminal=ends,twin=same,aa=aa,intact=intact,valid=valid)
        return valid

    ok=check("direct",direct)
    graphs={}
    traces={}
    for a in run.order(ARMS[p]):
        graphs[a],traces[a]=capture(direct[a],1)
    info=inspect(c,traces,sms,threads)
    ok=check("graph",graphs) and ok
    run.write("setup",traces=traces,routes=info,same_address=True,input_prefix=stamp(inputs),digest=digest,
              elapsed=sync_time()-start)
    if not smoke and ok:
        for phase in run.order(PHASES):
            for a in BASE:
                poison(a)
            run.bench(graphs,phase,blocks=31,prep=PHASES[phase])
            ok=check("after_"+phase,graphs,True) and ok
    run.write("finish",valid=ok,elapsed=sync_time()-start)
    return ok


@torch.inference_mode()
def main(pr,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    verify()
    base=[item for item in manifest() if int(item["pr"]) in PRS]
    builds=variants(on_device=True)
    schedule=order(pr,r)
    with session(folder/f"{pr}-{r}.jsonl.gz",seed(pr,r),[str(HERE/f) for f in CODE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        failures=[]
        sms=torch.cuda.get_device_properties(0).multi_processor_count
        threads=max_threads()
        with dnn(stream) as (handle,version):
            run.write("change",pr=pr,run=r,smoke=smoke,baseline=base,builds=builds,cudnn=version,
                      sm_count=sms,threads=threads)
            for pos,c in enumerate(schedule):
                init=value_seed(c,r)
                torch.manual_seed(init)
                run.tags=dict(pr=pr,run=r,index=c["index"],pos=pos)
                run.write("case",params=c,input_seed=init)
                print("case",pr,r,pos,c["index"],flush=True)
                if not evaluate(run,c,stream,handle,sms,threads,smoke):
                    failures.append(c["index"])
        run.tags={}
        run.write("complete",count=len(schedule),failures=failures,hw=telemetry())
    print("complete",pr,r,len(schedule),"failed",failures,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",type=int,required=True,choices=PRS)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    a=parser.parse_args()
    main(a.pr,a.run,a.smoke,a.out)
