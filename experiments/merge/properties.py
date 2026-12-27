"""Measure the launch-binding property-query control on matched inputs."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .framework import BASE,FILES,FW,MANIFEST,bind,digest,dnn,manifest,stamp,submit
from .framework_check import signature,validate
from .framework_data import guard,result,tensors,stride_failure
from .fw_variant_load import library,validate as variants
from .properties_design import GROUPS,MODES,normalized,order,seed,values

ROOT=RESULTS/"properties"
CODE=FILES+("properties.py","properties_design.py","PROPERTIES.md","fw_variant.py","fw_variant_load.py",
            "framework_check.py","burst.py","burst_design.py")


def evaluate(run,c,stream,handle,smoke):
    start=sync_time()
    assert not stride_failure(c)
    original,gold,aux=tensors(c)
    guards=[]
    inputs={k:guard(t,guards).copy_(t) for k,t in original.items()}
    outs,temps,normal=bind(c,inputs,gold,guards,stream,handle)
    fingerprint=stamp(inputs)
    work={"unmodified":normal}
    counters={}
    for mode in MODES:
        batch=work[mode]={}
        for a,fn in normal.items():
            dll=library("properties",c["pr"],"new" if a=="new" else "old")
            counters[a]=dll.fw_calls
            params=FW.from_buffer_copy(fn.args[1])
            if mode=="copy":
                params.flags|=0x40000000
            batch[a]=partial(submit,dll.fw_launch,params)
    counts={}
    # Prime per-process static caches in lookup mode. Record this invocation
    # separately so one-time initialization cannot masquerade as a steady call.
    first={}
    for a in BASE:
        work["lookup"][a]()
        first[a]=counters[a]()
    def poison():
        for group in outs.values():
            for y in group.values():
                y.fill_(torch.nan if y.is_floating_point() else -128)

    def check(mode,stage):
        q={a:result(c,t,gold,aux) for a,t in outs.items()}
        equal={k:torch.equal(v,outs["aa"][k]) for k,v in outs["old"].items()}
        intact=all(torch.equal(t,original[k]) for k,t in inputs.items())
        safe=all(bool((torch.cat([g for g in guards if g.dtype==dt])==25).all())
                 for dt in sorted({s.dtype for s in guards},key=str))
        ok=intact and safe and all(z["valid"] for z in q.values())
        run.write("check",stage=stage,mode=mode,quality=q,duplicate_equal=equal,guards=safe,intact=intact,valid=ok)
        return ok

    def invoke(mode,a):
        work[mode][a]()
        if mode!="unmodified":
            n=counters[a]()
            assert n>=0 and counts.setdefault(a,n)==n,(a,n,counts,first)

    valid=True
    traces={}
    full={}
    measured={}
    for mode in ("unmodified",*run.order(MODES)):
        poison()
        for a in run.order(BASE):
            invoke(mode,a)
        valid=check(mode,"direct") and valid
        poison()
        for a in run.order(BASE):
            replay,ns=capture(work[mode][a],1)
            if mode!="unmodified":
                assert counters[a]()==counts[a],(a,counters[a](),counts,first)
            replay()
            if mode=="unmodified":
                traces[a]=ns
                full[a]=signature(ns,True)
            else:
                assert normalized(ns)==normalized(traces[a]),(a,ns,traces[a])
                measured.setdefault(mode,{})[a]=ns
        valid=check(mode,"graph") and valid
    assert counts["old"]==counts["aa"]
    assert all(signature(measured["lookup"][a],True)==signature(measured["copy"][a],True) for a in BASE)
    hashes=validate(c,traces)
    run.write("setup",short=traces,signatures=hashes,full=full,calls=counts,measured=measured,first=first,
              input_prefix=fingerprint,elapsed=sync_time()-start)
    if not smoke and valid:
        funcs={mode+"_"+a:work[mode][a] for mode in MODES for a in BASE}
        poison()
        run.bench(funcs,"direct",blocks=31,prep="evict")
        valid=check("both","terminal") and valid
        for mode in run.order(MODES):
            poison()
            for a in run.order(BASE):
                invoke(mode,a)
            valid=check(mode,"after") and valid
    run.write("finish",valid=valid,elapsed=sync_time()-start)
    return valid


@torch.inference_mode()
def main(group,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    manifest()
    build=variants("properties",on_device=True)
    schedule=order(group,r)
    with session(folder/f"{group}-{r}.jsonl.gz",seed(group,r),[str(HERE/f) for f in CODE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        failures=[]
        with dnn(stream) as (handle,version):
            run.write("change",group=group,run=r,smoke=smoke,builds=build,cudnn=version,
                      build_sha256=digest((RESULTS/MANIFEST).read_bytes()))
            for pos,c in enumerate(schedule):
                init=values(c,r)
                torch.manual_seed(init)
                run.tags=dict(run=r,pr=c["pr"],index=c["index"],pos=pos)
                run.write("case",params=c,input_seed=init)
                print("case",group,r,pos,c["pr"],c["index"],flush=True)
                if not evaluate(run,c,stream,handle,smoke):
                    failures.append((c["pr"],c["index"]))
        run.tags={}
        run.write("complete",count=len(schedule),failures=failures,hw=telemetry())
        print("complete",group,r,len(schedule),"failed",failures,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=GROUPS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    main(a.group,a.run,a.smoke,a.out)
