"""LightLLM #1676 on real scores, following the common producer, and inside the complete model."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import gc

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import RESULTS,HERE
from .driver_graph import launches
from .framework_check import signature
from .greedy_plan import (KEYS,PR,ARMS,SECTIONS,documents,plan,seed,selections,synthetic)
from .light_cases import check,reference
from .light_frame import bindings
from .lm_inputs import signature as tensor_digest
from .site_assets import language_model
from .warper_call import Inputs
from .warper_design import verify
from .warper_assets import archive,examples,sources
from .warper_nodes import difference

CODE=("GREEDY.md","greedy_plan.py","greedy_model.py","greedy_suite.py","driver_graph.py",
      "light_frame.py","light_cases.py","light_sources.csv","light_changes.csv","light_origins.csv",
      "warper_design.py","warper_call.py","warper_documents.csv","warper_assets.py","warper_assets.csv",
      "warper_nodes.py","warper_sources.csv","framework_check.py","site_assets.py","models.py",
      "score_path_call.py","lm_inputs.py","resources.csv","locked.sh")
ROOT=RESULTS/"greedy"


def capture(fn):
    for _ in range(3):
        fn()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    output=fn()
    g.capture_end()
    g.instantiate()
    g.replay()
    sync_time()
    return g.replay,output,launches(g)


def trace(producer,full,local,synthetic):
    n=producer[2]
    tag=signature(n,True)
    arms={}
    assert len(n)>100
    for a in ARMS:
        selector=local[a][2]
        rest=difference(full[a][2],selector)
        assert signature(rest,True)==tag
        assert len(rest)==len(n) and signature(selector,True)==signature(synthetic[a][2],True)
        arms[a]=dict(kernels=selector,model_nodes=len(full[a][2]),rest=signature(rest,True))
    assert signature(arms["aa"]["kernels"],True)==signature(arms["old"]["kernels"],True)
    return dict(producer=tag,producer_nodes=len(n),arms=arms)


def split_clock(run,net,ops):
    """Common prefix and separate real tail graph. Observe all three intervals in the same try."""
    order=[run.order(ops) for _ in range(31)]
    events=[tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(31*len(ops))]
    for trio in events:
        for e in trio:
            e.record()
    for _ in range(3):
        for name in run.order(ops):
            net()
            ops[name]()
    before=sync_time()
    torch.cuda._sleep(2500000)
    rot=[arm for block in order for arm in block]
    for arm,(a,b,c) in zip(rot,events,strict=True):
        call=ops[arm]
        a.record()
        net()
        b.record()
        call()
        c.record()
    elapsed=sync_time()-before
    for phase,i,j in (("producer",0,1),("tail",1,2),("split",0,2)):
        ticks={a:[] for a in ops}
        for name,trio in zip(rot,events,strict=True):
            ticks[name].append(round(1000*trio[i].elapsed_time(trio[j]),6))
        run.write("time",phase=phase,prep="segmented",inner=1,samples=ticks,order=order,hw=telemetry(),
                  wall_s=elapsed,shared_clock="split")


def same_score(x,y):
    return (x.shape==y.shape and x.dtype==y.dtype==torch.float32 and x.is_contiguous()
            and y.is_contiguous() and torch.equal(x.view(torch.int32),y.view(torch.int32)))


def end_to_end(net,op):
    logits=net()
    return logits,op(logits)


def setting(run,c,r,tokens,net,ops):
    start=sync_time()
    b=c["batch"]
    digits=documents(c["model"],r,b)
    q=dict(rows=b,vocab=c["vocab"])
    torch.manual_seed(synthetic(c["model"],r,b))
    random=torch.randn(b,c["vocab"],device="cuda",dtype=torch.float32)
    frozen=random.clone()
    # The same real input cache with unchanged storage backs every capture.
    x=Inputs(net,c,{0:tokens[:b]})
    hashes=x.digests()
    real=x.assign(0)
    assert real.is_contiguous() and real.dtype==torch.float32 and real.isfinite().all()
    assert x.intact(0)
    answer=reference(PR,q,(real,))
    generic=reference(PR,q,(random,))
    call=dict(old=ops[0],aa=ops[0],new=ops[1])
    direct={a:end_to_end(x.full,call[a]) for a in run.order(ARMS)}
    ok0=all(same_score(z[0],real) for z in direct.values())
    tests=check(PR,q,(real,),{a:z[1] for a,z in direct.items()},answer)
    initial=ok0 and all(u["valid"] for u in tests.values()) and x.intact(0)
    run.write("case",c=c,documents=digits,hashes=hashes,synthetic=tensor_digest((random,)),
              token_ids=tensor_digest((answer[0],)),initial=initial,checks=tests)
    if not initial:
        return False
    del direct
    producer=capture(x.full)
    assert same_score(producer[1],real)
    sample={}
    local={}
    full={}
    for a in run.order(ARMS):
        local[a]=capture(partial(call[a],producer[1]))
        sample[a]=capture(partial(call[a],random))
        full[a]=capture(partial(end_to_end,x.full,call[a]))
    seq=run.order(SECTIONS)
    profiles=trace(producer,full,local,sample)
    run.write("setup",sections=seq,**profiles,seconds=sync_time()-start,hw=telemetry())

    def validate(phase,mode,arms):
        if mode=="before":
            for a in run.order(ARMS):
                output=arms[a][1]
                if phase=="full":
                    output[0].fill_(torch.nan)
                    output=output[1]
                output[0].fill_(-1)
                output[1].fill_(torch.nan)
                if phase=="split":
                    producer[1].fill_(torch.nan)
                    producer[0]()
                arms[a][0]()
        if phase=="full":
            vals={a:arms[a][1][1] for a in ARMS}
        else:
            vals={a:arms[a][1] for a in ARMS}
        intact=(x.intact(0) and same_score(producer[1],real) and torch.equal(random,frozen)
                and all(same_score(full[a][1][0],real) for a in ARMS))
        scores,want=(random,generic) if phase=="synthetic" else (real,answer)
        tests=check(PR,q,(scores,),vals,want)
        ok=intact and all(u["valid"] for u in tests.values())
        run.write("check",phase=phase,stage=mode,tests=tests,intact=intact,valid=ok)
        return ok

    for phase in seq:
        targets=(sample if phase=="synthetic" else full if phase=="full" else local)
        if not validate(phase,"before",targets):
            return False
        if r<3:
            graphs={a:g[0] for a,g in targets.items()}
            if phase=="split":
                split_clock(run,producer[0],graphs)
            else:
                prep={"synthetic":"evict","cold":"evict","repeat":"repeat","full":None}[phase]
                run.bench(graphs,phase,blocks=31,prep=prep)
            if not validate(phase,"after",targets):
                return False
    assert x.digests()==hashes
    return True


@torch.inference_mode()
def main(key,r,folder):
    assert r!=3 or folder.resolve()!=ROOT.resolve()
    assets,pinned=verify()
    assert pinned==list(sources())
    weights=archive(key)
    assert [t for t in assets if t["model"]==key]==[{k:str(v) for k,v in q.items()} for q in weights]
    ids=examples(key,r)
    tokens=[ids[i][j] for i,j in selections(key,r)]
    cases=plan(key,r)
    with session(folder/f"{key}-{r}.jsonl.gz",seed(key,r),[str(HERE/f) for f in CODE]) as run:
        ops,sources_=bindings(PR)
        net=language_model(key,torch.float16).cuda()
        assert net.config._attn_implementation=="sdpa"
        run.write("model",model=key,run=r,smoke=r==3,weights=weights,upstream=sources_,source=pinned,
                  implementation=net.__class__.__module__,layers=net.config.num_hidden_layers,cases=cases)
        failures=[]
        for pos,c in enumerate(cases):
            run.tags=dict(model=key,run=r,pos=pos,context=c["context"],batch=c["batch"])
            print("start",key,r,pos+1,len(cases),c["context"],c["batch"],flush=True)
            start=sync_time()
            ok=setting(run,c,r,tokens,net,ops)
            run.write("finish",valid=ok,seconds=sync_time()-start,hw=telemetry())
            if not ok:
                failures.append(pos)
                print("invalid",key,r,pos,flush=True)
            run.tags={}
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete",failures=failures,hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--model",choices=KEYS,required=True)
    cli.add_argument("--run",type=int,choices=range(4),required=True)
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.model,a.run,a.out)
