"""K3b. Timed last-token inference with natural or explicit attention paths."""
from argparse import ArgumentParser
from functools import partial
import gc
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.assets import CORPUS,HASHES
from experiments.pilot.common import session,sync_time,telemetry
from .aten import fingerprint,reference
from .build import HERE,RESULTS
from .driver_graph import launches
from .score_path_assets import MODELS,definition,hashed,requests
from .score_path_call import Forward,cache_hash,metadata,model,quality,signature
from .score_path_design import (BLOCKS,FULL,LOCAL,PHASES,LIMITS,TEXT,expected,order,request_order,seed)
from .soft import inspect_output,load

FILES=("SCORE_MASK.md","score_path.py","score_path_assets.py","score_path_call.py","score_path_design.py",
       "score_path_docs.csv","score_path_models.csv","SCORE_PATH.md","soft.py","soft_design.py",
       "soft_build.py","aten.py","aten_build.py","aten_extract.py","aten_design.py","driver_graph.py")


def capture(fn):
    for _ in range(2):
        fn()
    sync_time()
    graph=torch.cuda.CUDAGraph(keep_graph=True)
    graph.capture_begin()
    out=fn()
    graph.capture_end()
    graph.instantiate()
    detail=signature(launches(graph))
    out.fill_(torch.nan)
    graph.replay()
    return graph.replay,out,detail


def graphs(run,runner):
    plans,outputs,nodes={},{},{}
    for phase in PHASES:
        plans[phase],outputs[phase],nodes[phase]={},{},{}
        full=phase=="full"
        for arm in run.order(FULL if full else LOCAL):
            fn=partial(runner.full,arm) if full else partial(runner.local,arm,phase)
            replay,y,meta=capture(fn)
            assert not meta["missing"]
            if arm in LOCAL or arm in FULL[:-3]:
                assert meta["routes"]==expected(arm,runner.q,full),(arm,meta,runner.q)
            plans[phase][arm]=replay
            outputs[phase][arm]=y
            nodes[phase][arm]=meta
    run.write("setup",plans=nodes,trace=runner.trace,allocated=torch.cuda.memory_allocated(),hw=telemetry())
    return plans,outputs


def identical(d,live):
    assert set(d)==set(live)
    return {a:torch.equal(y,d[a]) for a,y in live.items()}


def local(runner,phase):
    q=runner.q
    ref=reference(dict(op="softmax"),(runner.promoted,None,None))
    dt=q["dtype"] if phase=="operator" else "fp32"
    trial=dict(op="softmax",dtype=dt)
    direct={a:runner.local(a,phase) for a in LOCAL}
    quality={a:inspect_output(y,ref,trial) for a,y in direct.items()}
    assert all(torch.equal(direct[h+"_old"],direct[h+"_aa"]) for h in TEXT)
    return direct,quality


def complete(runner,baseline):
    q=runner.q
    d={a:runner.full(a) for a in FULL}
    assert torch.equal(d["default"],d["default_new"]) and torch.equal(d["default"],baseline["sdpa"])
    assert torch.equal(d["stock"],baseline["eager"])
    for h in TEXT:
        assert torch.equal(d[h+"_old"],d[h+"_aa"])
    checks={}
    for a,x in d.items():
        ref=d[a[0]+"_old"] if a in FULL[:-3] else d["default" if a.startswith("default") else "stock"]
        checks[a]=dict(old=quality(x,ref,q["dtype"]),stock=quality(x,d["stock"],q["dtype"]),
                       native=quality(x,d["default"],q["dtype"]),hash=fingerprint(x))
    return d,checks


def sample(run,runner):
    baseline={mode:runner.original(mode) for mode in ("eager","sdpa")}
    remember=runner.full("stock",True)
    assert torch.equal(remember,baseline["eager"]) and torch.equal(runner.promoted,runner.input.float())
    inputs=dict(ids=fingerprint(runner.ids),prefix=cache_hash(runner.legacy),
                actual=fingerprint(runner.input),fp32=fingerprint(runner.promoted))
    phases=run.order(PHASES)
    run.write("inputs",**inputs,phases=phases)
    return inputs,phases,baseline


def assess(run,runner,phase,baseline,graphs,obs,smoke):
    full=phase=="full"
    direct,checks=complete(runner,baseline) if full else local(runner,phase)
    for a in run.order(graphs):
        obs[a].fill_(torch.nan)
        graphs[a]()
    before=identical(direct,obs)
    assert all(before.values())
    run.write("quality",phase=phase,before=before,checks=checks)
    if smoke:
        for a in run.order(graphs):
            graphs[a]()
    else:
        run.bench(graphs,phase,blocks=BLOCKS[phase])
    after=identical(direct,obs)
    assert all(after.values())
    if full:
        success={a:z["old"]["valid"] and (z["stock"]["valid"] or a.startswith("default"))
                 for a,z in checks.items()}
    else:
        success={a:v["valid"] for a,v in checks.items()}
    run.write("check",phase=phase,after=after,accepted=success,valid=all(success.values()))
    return sum(not x for x in success.values())


def setting(run,net,q,ops,docs,r,pos,smoke):
    t=sync_time()
    k=q["model"]
    runner=Forward(net,q,ops)
    indices=request_order(k,r,q["index"])
    if smoke:
        indices=indices[:1]
    run.tags=dict(model=k,run=r,index=q["index"],position=pos)
    run.write("case",q=q,order=indices)
    total=0
    for j,i in enumerate(indices):
        doc,tokens=docs[i]
        ids=tokens[:q["n"]]
        runner.assign(torch.tensor([ids],device="cuda",dtype=torch.long))
        if j==0:
            runner.full("stock",True)
            plans,held=graphs(run,runner)
        run.tags["request"]=i
        run.write("request",doc=doc,hash=hashed(ids),document=hashed(tokens))
        inputs,phases,baseline=sample(run,runner)
        failures=sum(assess(run,runner,phase,baseline,plans[phase],held[phase],smoke) for phase in phases)
        intact=dict(ids=fingerprint(runner.ids),prefix=cache_hash(runner.legacy),
                    actual=fingerprint(runner.input),fp32=fingerprint(runner.promoted))
        assert inputs==intact
        run.write("finish",failures=failures,intact=True,hw=telemetry())
        total+=failures
    run.tags.pop("request")
    run.write("end",failures=total,elapsed=sync_time()-t,hw=telemetry())
    run.tags={}
    return total


@torch.no_grad()
def main(args):
    k,r=args.model,args.run
    sources,ops={},{}
    for p in TEXT.values():
        sources[str(p)],ops[p]=load(p)
    with session(args.out/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/f for f in FILES]) as run:
        cases=order(k,r)
        docs=requests(k,r)
        nets={dtype:model(k,dtype) for dtype in sorted({q["dtype"] for q in cases})}
        run.write("configuration",model=k,run=r,smoke=args.smoke,builds=sources,definition=definition(k),
                  corpus=CORPUS,archive=HASHES["data.zip"],packages={n:version(n) for n in
                  ("transformers","tokenizers","safetensors")},metadata=metadata(nets["bf16"]),limits=LIMITS)
        failures=0
        for i,q in enumerate(cases):
            gc.collect()
            torch.cuda.empty_cache()
            bad=setting(run,nets[q["dtype"]],q,ops,docs,r,i,args.smoke)
            print(k,r,i,q["n"],q["q"],q["dtype"],"outside tolerance",bad,flush=True)
            failures+=bad
        run.write("complete",cases=len(cases),failures=failures)
        print("Complete",k,r,len(cases),"outside tolerance",failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--model",required=True,choices=MODELS)
    parser.add_argument("--run",required=True,type=int,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"score_path")
    main(parser.parse_args())
