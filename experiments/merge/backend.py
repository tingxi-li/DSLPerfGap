"""M2b. Full historical attention path within real Qwen single-request inference."""
from argparse import ArgumentParser
from functools import partial
import gc
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.assets import CORPUS,HASHES
from experiments.pilot.common import session,sync_time,telemetry
from .backend_call import Call,evaluate,node_summary
from .backend_integrity import PARTIAL,failure,integrity
from .backend_design import (BLOCKS,LABELS,LIMITS,MODELS,PAGE,REPS,definition,hashed,
                             load_docs,order,request_order,seed,verify)
from .backend_source import load,records
from .build import HERE,RESULTS
from .lm import capture
from .lm_inputs import signature
from .score_path_call import cache_hash,metadata,model

FILES=("BACKEND.md","backend.py","backend_call.py","backend_grid.csv","backend_docs.csv",
       "backend_source.py","backend_sources.csv","backend_design.py","score_path_assets.py",
       "score_path_models.csv","score_path_call.py","lm_frame.py","lm_design.py","lm.py",
       "lm_inputs.py","driver_graph.py","backend_integrity.py","BACKEND_RECORD.md")


def collect(run,obj):
    graphs,results,log={},{},{}
    for ph in LABELS:
        graphs[ph],results[ph],log[ph]={},{},{}
        for arm in run.order(LABELS[ph]):
            f=partial(getattr(obj,ph),arm)
            for _ in range(2):
                f()
            sync_time()
            replay,cmds=capture(f)
            y=replay()
            graphs[ph][arm]=replay
            results[ph][arm]=y
            log[ph][arm]=node_summary(cmds)
    run.write("capture",plans=log,trace=obj.trace,allocated=torch.cuda.memory_allocated())
    return graphs,results


def prove(run,obj,ph,baseline,graphs,outputs,smoke):
    direct,checks={},{}

    def check_first():
        return all(torch.equal(obj.linear[0,i,obj.start:obj.n],t) for i,t in enumerate(obj.inputs[1:]))

    def intact():
        return obj.prefix_ok() and torch.isfinite(obj.linear[:(obj.layers if ph=="full" else 1),
                 :,obj.start:obj.n]).all().item()

    for a in run.order(LABELS[ph]):
        obj.poison(-7 if a=="aa" else 11)
        direct[a]=getattr(obj,ph)(a)
        if a!="stock":
            assert check_first() and intact()
    for a,y in direct.items():
        checks[a]=dict(stock=evaluate(y,baseline,ph),old=evaluate(y,direct["old"],ph),
                       output=signature((y,)))
    def replay(stage):
        matched={}
        for a in run.order(LABELS[ph]):
            outputs[a].fill_(torch.nan)
            obj.poison(-19 if stage=="before" else 23)
            graphs[a]()
            if a!="stock":
                assert check_first() and intact()
            matched[a]=torch.equal(outputs[a],direct[a])
        return matched
    before=replay("before")
    run.write("checks",phase=ph,quality=checks,before=before,reference=signature((baseline,)))
    if not smoke:
        run.bench(graphs,ph,blocks=BLOCKS[ph],warm=2)
    else:
        for a in run.order(LABELS[ph]):
            graphs[a]()
    terminal={a:torch.equal(direct[a],y) for a,y in outputs.items()}
    after=replay("after")
    previous=bool(run.partial) and failure(run.tags,ph)
    decisions={a:integrity(obj.q,ph,a,t,before,terminal,after,previous) for a,t in checks.items()}
    run.write("replay",phase=ph,after=after,terminal=terminal,decisions=decisions)
    return sum(1-v["valid"] for a,v in decisions.items() if a!="stock")


def setting(run,k,r,net,q,bank,docs,pos,smoke):
    t0=sync_time()
    obj=Call(net,q,bank)
    seq=request_order(k,r,q["n"],q["q"])[:1 if smoke else REPS]
    run.tags=dict(model=k,run=r,index=q["index"],pr=q["pr"],position=pos)
    run.write("case",params=q,order=seq)
    bad=0
    for j,i in enumerate(seq):
        doc,ids=docs[i]
        obj.assign(ids)
        ref,y=obj.observe()
        inputs=obj.check_input()
        history=cache_hash(obj.legacy)
        if j==0:
            graphs,outputs=collect(run,obj)
        run.tags["request"]=i
        modes=run.order(LABELS)
        run.write("request",doc=doc,document=hashed(ids),prefix=hashed(ids[:q["n"]]),phases=modes,
                  inputs=inputs,history=history)
        failures=0
        for ph in modes:
            baseline=y if ph=="local" else ref
            failures+=prove(run,obj,ph,baseline,graphs[ph],outputs[ph],smoke)
        assert inputs==obj.check_input() and history==cache_hash(obj.legacy) and obj.prefix_ok()
        bad+=failures
        run.write("finish",failed=failures,inputs=True,hw=telemetry())
        run.tags.pop("request")
    run.write("end",failed=bad,seconds=sync_time()-t0,peak=torch.cuda.max_memory_allocated(),hw=telemetry())
    run.tags={}
    return bad


@torch.no_grad()
def main(args):
    k,r=args.model,args.run
    verify()
    with session(args.out/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/file for file in FILES]) as run:
        net=model(k,"fp16")
        modules=load()
        docs=load_docs(k,r)
        cases=order(k,r)
        prior=HERE/"attempts/backend/qwen-0-partial.jsonl.gz"
        run.partial=None
        if prior.is_file() and k=="qwen" and r==0 and not args.smoke:
            from hashlib import sha256
            run.partial=sha256(prior.read_bytes()).hexdigest()
            assert run.partial==PARTIAL
        run.write("configuration",partial=run.partial,model=k,run=r,smoke=args.smoke,source=records(),model_info=definition(k),
                  corpus=CORPUS,data=HASHES["data.zip"],task="vcsum",metadata=metadata(net),page=PAGE,
                  limits=LIMITS,packages={n:version(n) for n in ("transformers","tokenizers","safetensors")})
        bad=0
        for pos,q in enumerate(cases):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(k,r,pos,q["pr"],q["mode"],q["n"],q["q"],flush=True)
            failed=setting(run,k,r,net,q,modules,docs,pos,args.smoke)
            if failed:
                print("Outside tolerance",q["index"],failed,flush=True)
            bad+=failed
        run.write("complete",n=len(cases),failed=bad)
        print("Complete",k,r,len(cases),"outside tolerance",bad)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"backend")
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
