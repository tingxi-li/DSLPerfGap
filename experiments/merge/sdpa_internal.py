"""Resident full-model replays intercepting the native CUDA Softmax operator."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import gc
from importlib.metadata import version
import inspect
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import masking_utils
from transformers.integrations import sdpa_attention as attention

from experiments.pilot.assets import CORPUS,HASHES
from experiments.pilot.common import session,sync_time,telemetry
from .aten import fingerprint
from .aten_frame import digest
from .build import HERE,RESULTS
from .score_path import capture,FILES as CORE
from .score_path_assets import definition,hashed,requests
from .score_path_call import Forward,MaskTorch,cache_hash,metadata,model,quality
from .score_path_design import LIMITS,TEXT,assignment
from .sdpa_internal_design import (MODEL,ARMS,BLOCKS,order,seed,requests_order,signature)
from .soft import load

FILES=(*CORE,"sdpa_internal.py","sdpa_internal_design.py","SDPA_INTERNAL.md")


class SDPA(Forward):
    @contextmanager
    def intercept(self,arm):
        q=self.q
        calls=[]
        explicit=[]
        desc=[]
        points=assignment(arm,q["layers"])
        sdpa=F.scaled_dot_product_attention
        softmax=F.softmax

        def wrap(query,key,value,*a,**kw):
            assert query.shape==(1,q["heads"],q["q"],q["width"])
            assert key.shape==value.shape==(1,key.shape[1],q["n"],q["width"])
            assert kw["dropout_p"]==0
            desc.append((query.shape[1],key.shape[1],int(kw.get("enable_gqa",False)),
                         int(kw["attn_mask"] is not None),int(kw["is_causal"])))
            return sdpa(query,key,value,*a,**kw)

        def seen(*a,**kw):
            explicit.append(1)
            return softmax(*a,**kw)

        def point(x,dim,half_to_float):
            assert not half_to_float and dim in (-1,x.ndim-1)
            assert x.shape==(1,q["heads"],q["q"],q["n"]) and x.is_contiguous()
            assert x.dtype==torch.float32 and x.data_ptr()%16==0 and x.is_cuda
            assert len(calls)+1==len(desc)
            calls.append(points[len(calls)])
            return self.endpoint(calls[-1],x)

        with ExitStack() as stack:
            if q["expand"]:
                stack.enter_context(patch.object(attention,"use_gqa_in_sdpa",lambda mask,key:False))
            stack.enter_context(patch.object(masking_utils,"torch",MaskTorch()))
            stack.enter_context(patch.object(F,"scaled_dot_product_attention",wrap))
            stack.enter_context(patch.object(F,"softmax",seen))
            if arm!="stock":
                lib=stack.enter_context(torch.library._scoped_library("aten","IMPL","CUDA"))
                lib.impl("_softmax",point)
            def apply():
                calls.clear()
                desc.clear()
                explicit.clear()
                y=self.original("sdpa")
                assert len(set(desc))==1 and len(calls) in (0,q["layers"])
                vals=("queries","keys","gqa","masked","causal")
                out=dict(**dict(zip(vals,desc[0],strict=True)),layers=len(desc),
                         calls=len(calls),explicit=len(explicit))
                assert self.trace.setdefault(arm,out)==out
                return y
            yield apply

    def direct(self,arm):
        with self.intercept(arm) as call:
            return call()


def graphs(run,runner):
    plans,outputs,nodes={},{},{}
    for arm in run.order(ARMS):
        with runner.intercept(arm) as fn:
            plans[arm],outputs[arm],nodes[arm]=capture(fn)
    for a in ARMS:
        signature(runner.q,a,runner.trace[a],nodes[a],nodes["stock"])
    for h in TEXT:
        assert nodes[h+"_old"]==nodes[h+"_aa"]
    run.write("setup",plans=nodes,trace=runner.trace,allocated=torch.cuda.memory_allocated())
    return plans,outputs


def checks(runner):
    q=runner.q
    native=runner.original("sdpa")
    ref=native
    if q["expand"]:
        with patch.object(attention,"use_gqa_in_sdpa",lambda mask,key:False):
            ref=runner.original("sdpa")
    obs={a:runner.direct(a) for a in ARMS}
    assert torch.equal(ref,obs["stock"])
    for h in TEXT:
        assert torch.equal(obs[h+"_old"],obs[h+"_aa"])
    result={}
    for a,x in obs.items():
        if not runner.trace[a]["calls"]:
            assert torch.equal(x,ref)
        base=obs[a[0]+"_old"] if a!="stock" else ref
        result[a]=dict(old=quality(x,base,q["dtype"]),stock=quality(x,ref,q["dtype"]),
                       native=quality(x,native,q["dtype"]),hash=fingerprint(x))
    return obs,result


def assess(run,runner,plans,obs,smoke):
    direct,results=checks(runner)
    for a in run.order(plans):
        obs[a].fill_(torch.nan)
        plans[a]()
    before={a:torch.equal(obs[a],direct[a]) for a in ARMS}
    assert all(before.values())
    run.write("quality",before=before,checks=results)
    if smoke:
        for a in run.order(plans):
            plans[a]()
    else:
        run.bench(plans,"full",blocks=BLOCKS)
    after={a:torch.equal(obs[a],direct[a]) for a in ARMS}
    assert all(after.values())
    accepted={k:v["old"]["valid"] and v["stock"]["valid"] for k,v in results.items()}
    run.write("check",after=after,accepted=accepted)
    return sum(not x for x in accepted.values())


def setting(run,net,q,ops,docs,r,pos,smoke):
    t=sync_time()
    runner=SDPA(net,q,ops)
    indices=requests_order(r,q["index"])
    if smoke:
        indices=indices[:1]
    run.tags=dict(model=MODEL,run=r,index=q["index"],position=pos)
    run.write("case",q=q,order=indices)
    total=0
    for j,i in enumerate(indices):
        doc,tokens=docs[i]
        ids=tokens[:q["n"]]
        runner.assign(torch.tensor([ids],device="cuda",dtype=torch.long))
        if j==0:
            plans,held=graphs(run,runner)
        run.tags["request"]=i
        inp=dict(ids=fingerprint(runner.ids),prefix=cache_hash(runner.legacy))
        run.write("request",doc=doc,hash=hashed(ids),document=hashed(tokens),**inp)
        failures=assess(run,runner,plans,held,smoke)
        assert inp==dict(ids=fingerprint(runner.ids),prefix=cache_hash(runner.legacy))
        run.write("finish",failures=failures,intact=True,hw=telemetry())
        total+=failures
    run.tags.pop("request")
    run.write("end",failures=total,elapsed=sync_time()-t,hw=telemetry())
    run.tags={}
    print(pos,q["dtype"],q["n"],q["q"],q["expand"],runner.trace["a_new"],total,"fail",
          round(sync_time()-t,1),"s",flush=True)
    return total


@torch.no_grad()
def main(args):
    r=args.run
    sources,ops={},{}
    for p in TEXT.values():
        sources[str(p)],ops[p]=load(p)
    with session(args.out/f"{MODEL}-{r}.jsonl.gz",seed(r),[HERE/f for f in FILES]) as run:
        cases=order(r)
        docs=requests(MODEL,r)
        nets={dtype:model(MODEL,dtype) for dtype in sorted({q["dtype"] for q in cases})}
        run.write("configuration",model=MODEL,run=r,smoke=args.smoke,builds=sources,definition=definition(MODEL),
                  corpus=CORPUS,archive=HASHES["data.zip"],packages={n:version(n) for n in
                  ("transformers","tokenizers","safetensors")},metadata=metadata(nets["bf16"]),limits=LIMITS,
                  sdpa=digest(inspect.getsource(attention)))
        failures=0
        for i,q in enumerate(cases):
            gc.collect()
            torch.cuda.empty_cache()
            failures+=setting(run,nets[q["dtype"]],q,ops,docs,r,i,args.smoke)
        run.write("complete",cases=len(cases),failures=failures)
        print("Complete",r,len(cases),"outside tolerance",failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--run",required=True,type=int,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"sdpa_internal")
    main(parser.parse_args())
