"""Follow the newly exposed BF16 RMSNorm change into complete decoder graphs."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import partial
import gc
import math
from pathlib import Path
from unittest.mock import patch

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .framework import FW,FILES,binary,dnn,manifest,submit
from .framework_data import guard,compare
from .framework_check import signature as kernel_signature
from .greedy_model import capture
from .greedy_plan import documents,selections
from .lm_inputs import signature
from .rms_model_plan import (ARMS,MODELS,SHIFT,PHASES,WIDTH,active,expected,plan,names,seed,use_parent)
from .shift import timing
from .site_assets import language_model
from .unit_dispatch import shifted,control
from .unit_dispatch_build import validate,RMS
from .warper_call import Inputs
from .warper_assets import archive,examples,sources
from .warper_design import verify

CODE=FILES+("RMS_MODELS.md","rms_model.py","rms_model_plan.py","unit_dispatch.py",
            "unit_dispatch_build.py","unit_dispatch_design.py","shift.py","greedy_model.py",
            "greedy_plan.py","warper_call.py","warper_assets.py","warper_design.py","lm_inputs.py",
            "warper_assets.csv","warper_documents.csv","warper_sources.csv","site_assets.py","models.py",
            "resources.csv","framework_check.py","score_path_call.py")
ROOT=RESULTS/"rms_model"


def quality(ref,x):
    assert ref.shape==x.shape and x.dtype==ref.dtype==torch.float32 and x.ndim==2
    d=(x-ref).abs()
    norm=torch.linalg.vector_norm(ref,dim=-1)
    ratio=torch.linalg.vector_norm(d,dim=-1)/norm.clamp_min(1e-12)
    rel=float(ratio.max())
    peak=float(d.max())
    finite=bool(math.isfinite(rel) and math.isfinite(peak))
    return dict(finite=finite,rel=rel if finite else None,peak=peak if finite else None,
                top1=torch.equal(ref.argmax(-1),x.argmax(-1)),strict=bool((d<=1e-4*(1+ref.abs())).all()),
                equal=torch.equal(ref,x))


def structure(net):
    assert net.config.hidden_size==WIDTH and net.config.rms_norm_eps==1e-5
    sites=[]
    for layer in net.model.layers:
        sites.extend((layer.input_layernorm,layer.post_attention_layernorm))
    sites.append(net.model.norm)
    assert sites==[m for m in net.modules() if type(m).__name__=="LlamaRMSNorm"]
    assert all(m.variance_epsilon==1e-5 and m.weight.dtype==torch.bfloat16 and m.weight.is_contiguous()
               and m.weight.numel()==WIDTH and m.weight.data_ptr()%16==0 for m in sites)
    return sites


def edges(nodes,t,arm,phase):
    """Retain the exact operator nodes and a digest of all surrounding calls."""
    rest=[]
    norm=[]
    classes=Counter()
    for event in nodes:
        name=event.get("kernel") or ""
        if "cuApplyRMSNorm_" in name:
            tag="old"
        elif "vectorized_rms_norm_kernel" in name:
            assert "fLi4E" in name or "fLi8E" in name
            tag="v4" if "fLi4E" in name else "v8"
        elif "RowwiseMomentsCUDAKernel" in name:
            tag="split"
        elif "RMSNormForwardCUDAKernel" in name:
            tag="apply"
        else:
            rest.append(event)
            continue
        assert event["status"]==0 and event["kind"]==0
        classes[tag]+=1
        norm.append(event)
    assert classes.pop("apply",0)==classes["split"] and classes==expected(t,arm,phase)
    assert len(rest)>100 if phase=="model" else not rest
    return dict(count=len(nodes),hist=dict(classes),kernels=norm,rest=len(rest),
                other=kernel_signature(rest,True),rms=kernel_signature(norm,True))


class Layer:
    def __init__(self,t,i,module,stream,handle):
        self.site,self.m=i,module
        self.gamma=module.weight
        self.initial=self.gamma.clone()
        self.guards=[]
        self.moved=shifted(self.gamma,self.guards,1)
        self.width=t["width"]
        self.rows=t["rows"]
        self.source=None
        template=self.gamma.new_empty((t["batch"],self.rows//t["batch"],self.width))
        self.y=guard(template,self.guards)
        self.a=guard(template.new_empty(self.rows,dtype=torch.float32),self.guards)
        assert self.y.data_ptr()%16==0
        self.views={}
        for arm in ARMS:
            scale=self.moved if arm in SHIFT else self.gamma
            fn=(binary(RMS,"old") if use_parent(arm,i) else control(RMS)
                if arm in ("four","split") else binary(RMS,"new"))
            q=FW(stream=stream,handle=handle,m=self.rows,n=self.width,inner=1,k=1,groups=1,
                 type=2,flags=dict(four=1,split=2).get(arm,0),
                 scale=scale.data_ptr(),y=self.y.data_ptr(),a=self.a.data_ptr())
            self.views[arm]=fn,q

    def poison(self):
        self.y.fill_(torch.nan)
        self.a.fill_(torch.nan)

    def execute(self,arm,x):
        assert x.shape==self.y.shape and x.is_contiguous() and x.dtype==self.gamma.dtype and x.data_ptr()%16==0
        fn,v=self.views[arm]
        v.x=x.data_ptr()
        submit(fn,v)
        return self.y

    def traced(self,arm,rows,hidden_states):
        x=hidden_states
        if rows is None:
            return self.execute(arm,x)
        assert len(rows)==self.site
        self.poison()
        original=x.clone()
        out=self.execute(arm,x)
        if arm=="old":
            self.source=original
        assert torch.equal(original,x)
        rows.append(self.check(original))
        return out

    def check(self,x):
        a=x.reshape(self.rows,self.width).double()
        inv=torch.rsqrt(a.square().mean(1)+1e-5)
        reference=(a*inv[:,None]*self.initial.double()).to(self.y.dtype).reshape_as(self.y)
        base=compare(inv.float(),self.a,"stats")
        y=compare(reference,self.y,"bf16")
        assert y["ok"] and base["ok"],(self.site,y,base)
        return dict(y=y["fraction"],a=base["fraction"])


class Normalization:
    def __init__(self,t,net,data,stream,handle):
        self.data,self.t=data,t
        self.ops=[Layer(t,i,m,stream,handle) for i,m in enumerate(structure(net))]
        assert len(self.ops)==t["sites"]
        self.guards=[v for op in self.ops for v in op.guards]

    def full(self,arm,checks=None):
        with ExitStack() as stack:
            for op in self.ops:
                stack.enter_context(patch.object(op.m,"forward",partial(op.traced,arm,checks)))
            return self.data.full()

    def local(self,arm,count):
        for op in self.ops[:count]:
            op.execute(arm,op.source)
        return self.ops[0].y

    def check(self):
        assert self.data.intact(0)
        for op in self.ops:
            assert torch.equal(op.initial,op.gamma) and torch.equal(op.initial,op.moved)
        assert all(bool((torch.cat([v for v in self.guards if v.dtype==dt])==25).all())
                   for dt in {x.dtype for x in self.guards})


def run_case(run,t,r,net,tokens,stream,handle,smoke):
    start=sync_time()
    x=Inputs(net,t,{0:[doc[:t["prompt"]] for doc in tokens[:t["batch"]]]})
    ref=x.assign(0)
    op=Normalization(t,net,x,stream,handle)
    run.write("case",params=t,documents=documents(t["model"],r,t["batch"]),inputs=x.digests(),
              alignment=[(s.gamma.data_ptr()%16,s.moved.data_ptr()%16) for s in op.ops])
    # All parent traces stay alive and unchanged during the two local phases.
    direct={}
    for arm in ARMS:
        checks=[]
        direct[arm]=op.full(arm,checks).clone()
        assert len(checks)==t["sites"] and bool(direct[arm].isfinite().all())
        run.write("reference",arm=arm,local=checks,old=quality(direct["old"],direct[arm]),
                  shifted=quality(direct.get("old1",direct["old"]),direct[arm]),
                  stock=quality(ref,direct[arm]),digest=signature([direct[arm]]))
    for a,b in (("old","aa"),("old","old1"),("old1","aa1"),("new1","split")):
        assert torch.equal(direct[a],direct[b]),(a,b)
    if t["native"]=="v4":
        assert torch.equal(direct["new"],direct["four"])
    op.check()
    acts=signature([s.source for s in op.ops])
    terms={}
    for phase in run.order(PHASES):
        count=1 if phase=="one" else t["sites"]
        graphs,storage,metadata={},{},{}
        for arm in run.order(names(phase)):
            fn=partial(op.full,arm) if phase=="model" else partial(op.local,arm,count)
            replay,output,nodes=capture(fn)
            metadata[arm]=edges(nodes,t,arm,phase)
            graphs[arm],storage[arm]=replay,output
            terms[phase,arm]=metadata[arm]["rms"]
        assert len({m["other"] for m in metadata.values()})==1
        def validate_graphs():
            check={}
            for arm in run.order(graphs):
                for stage in op.ops[:count]: stage.poison()
                graphs[arm]()
                if phase=="model":
                    assert torch.equal(storage[arm],direct[arm]),arm
                    check[arm]=signature([storage[arm]])
                else:
                    peak=[s.check(s.source) for s in op.ops[:count]]
                    check[arm]={k:max(q[k] for q in peak) for k in ("a","y")}
            op.check()
            return check
        before=validate_graphs()
        run.write("graphs",phase=phase,nodes=metadata,verified=before,activations=acts)
        if not smoke:
            timing(run,graphs,("norm",),lambda _:None,31,phase,"evict")
            assert before==validate_graphs()
        del graphs,storage,metadata,replay,output,validate_graphs
        gc.collect()
    for arm in ARMS:
        assert terms["model",arm]==terms["sequence",arm]
    assert signature([s.source for s in op.ops])==acts
    op.check()
    elapsed=sync_time()-start
    run.write("finish",valid=True,seconds=elapsed,hw=telemetry())
    print("complete",t["model"],t["index"],round(elapsed,2),flush=True)


@torch.inference_mode()
def main(key,r,folder):
    assert r!=3 or folder.resolve()!=ROOT.resolve()
    assets,pinned=verify()
    assert pinned==list(sources())
    weights=archive(key)
    assert [t for t in assets if t["model"]==key]==[{k:str(v) for k,v in q.items()} for q in weights]
    raw=examples(key,r)
    documents_=[raw[i][j] for i,j in selections(key,r)]
    controls,_=validate(device=True)
    builds=[t for t in manifest() if t["pr"]==str(RMS)]
    with session(folder/f"{key}-{r}.jsonl.gz",seed(key,r),[str(HERE/f) for f in CODE]) as run:
        net=language_model(key,torch.bfloat16).cuda()
        stream=torch.cuda.current_stream().cuda_stream
        cases=plan(key,r)
        with dnn(stream) as (handle,version):
            run.write("panel",model=key,run=r,cases=cases,weights=weights,source=pinned,cudnn=version,
                      builds=builds,controls=controls,smoke=r==3,epsilon=net.config.rms_norm_eps,
                      dtype=str(next(net.parameters()).dtype))
            for i,t in enumerate(cases):
                run.tags=dict(model=key,run=r,index=t["index"],pos=i)
                print("start",key,r,t["index"],t["context"],t["batch"],t["rows"],flush=True)
                run_case(run,t,r,net,documents_,stream,handle,r==3)
                run.tags={}
                gc.collect()
                torch.cuda.empty_cache()
        run.write("complete",count=len(cases),hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--run",type=int,choices=range(4),required=True)
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.model,a.run,a.out)
