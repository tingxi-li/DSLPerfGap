"""Diagnostic pivot counts, two-element interventions and Qasper confirmation."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
import gc
from pathlib import Path
from unittest.mock import patch

import torch
import tvm_ffi

from experiments.pilot.assets import CORPUS,HASHES
from experiments.pilot.common import session,telemetry
from . import air_model
from .air import Air,VERSIONS,fidelity
from .build import HERE,RESULTS
from .pivot_build import Probe
from .pivot_design import MODELS,cases,row,batches,slots,iteration_count
from .site_assets import language_model,model_info

FILES=air_model.FILES+("PIVOT.md","pivot.py","pivot_build.py","pivot_design.py","qasper.csv",
                       "partitions.py")


def changed_indices(spec):
    b=spec["batch"]
    return {"first":[0],"last":[b-1],"all":list(range(b))}[spec["which"]]


def grid(run,api,count,args):
    choices=list(enumerate(cases()))
    if args.smoke:
        choices=[choices[i] for i in (1,12,23,25,50)]
    for idx,case in run.order(choices):
        run.tags.update(index=idx,**case)
        print(run.tags,flush=True)
        b,v,k,p=(case[h] for h in ("batch","vocab","level","p"))
        gen=torch.Generator().manual_seed(38976+v+args.run*10)
        perm=torch.randperm(v,generator=gen)
        ref=torch.from_numpy(row(v,2))[perm]
        hard=torch.from_numpy(row(v,k))[perm]
        a=torch.empty((b,v),device="cuda")
        z=torch.empty_like(a)
        if run.order([False,True])[0]:
            a,z=z,a
        a.copy_(ref)
        z.copy_(a)
        changed=changed_indices(case)
        z[changed]=hard.cuda()
        assert int((a!=z).sum())==2*len(changed)*int(k!=2)
        trials={"old":("old",z),"aa":("old",z),"new":("new",z),
                "easy_old":("old",a),"easy_aa":("old",a),"easy_new":("new",a)}
        funcs={name:partial(api.apply,arm,x,p) for name,(arm,x) in trials.items()}
        graphs=run.capture(funcs,"pivot")
        for fn,_ in graphs.values():
            fn()
        if p<1:
            for tag,buf in (("easy_old",a),("old",z)):
                instrumented,observed=count(buf,p)
                expected=[iteration_count(k if tag=="old" and i in changed else 2) for i in range(b)]
                run.write("iterations",arm=tag,observed=observed,expected=expected,
                          exact=torch.equal(instrumented,graphs[tag][1]))
        for name,(_,out) in graphs.items():
            which,x=trials[name]
            gold=x
            if p<1:
                gold=torch.zeros_like(x).scatter_(1,x.argmax(-1,keepdim=True),1.)
            parent="easy_old" if name.startswith("easy_") else "old"
            anchor=fidelity(out,gold)
            pair=fidelity(out,graphs[parent][1])
            peer="easy_"+which
            run.write("check",arm=name,anchor=anchor,pair=pair,
                      valid=anchor["passed"] and pair["passed"],
                      exact_between_inputs=torch.equal(out,graphs[peer][1]))
        for prep in run.order(["evict","repeat"]):
            run.bench({a:fn for a,(fn,_) in graphs.items()},"pivot",blocks=31,prep=prep)
        del graphs,funcs,trials
        gc.collect()


def papers(run,api,count,args):
    name=args.model
    net=language_model(name,torch.float16).cuda()
    requests=list(batches(name,args.run))
    meta=list(slots(name,args.run))
    run.write("cases",metadata=model_info(name),windows=meta,corpus=CORPUS,data=HASHES["data.zip"])
    original=air_model.oracle
    for b in run.order([99] if args.smoke else air_model.BATCHES):
        run.tags.update(batch=b)
        requests_here=[x[:b].contiguous() for x in (requests[:1] if args.smoke else requests)]
        visited=Counter()
        # Only used for checking. Capture and timing use the untouched original dispatchers.
        def annotate(x,p):
            j=visited[p]
            visited[p]+=1
            reference=original(x,p)
            if p<1:
                y,counts=count(x,p)
                run.write("iterations",request=j,observed=counts,exact=torch.equal(y,api.apply("old",x,p)))
            return reference
        with patch.object(air_model,"oracle",annotate):
            air_model.measure(run,net,api,requests_here,args.smoke)
        assert visited==Counter({p:len(requests_here) for p in ((.5,) if args.smoke else air_model.POINTS)})
        print(run.tags,flush=True)
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main(args):
    seed=7752134+args.run*500+("grid",*MODELS).index(args.model)
    path=args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(path,seed,[str(HERE/x) for x in FILES]) as run,tvm_ffi.use_torch_stream():
        api,probe=Air(),Probe()
        run.tags=dict(run=args.run,model=args.model,pr=2752)
        run.write("configuration",git=VERSIONS,binaries=api.hashes,probe=probe.sha,
                  smoke=args.smoke,ffi=tvm_ffi.__version__)
        (grid if args.model=="grid" else papers)(run,api,probe,args)
        run.write("finished",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",required=True,choices=("grid",*MODELS))
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"pivot")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
