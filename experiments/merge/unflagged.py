"""Two matched historical implementations in each of eight new consumer tests."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from importlib import metadata
from pathlib import Path
import gc
import math
import torch
from experiments.pilot.common import session,sync_time,telemetry

from . import framework as fw
from .build import HERE
from .design import read
from .greedy_model import capture
from .greedy_plan import selections
from .lm_inputs import signature
from .site_assets import language_model
from .unflagged_assets import src,network,pixels,fingerprints
from .unflagged_call import Application,load_pair,native,watch,language,image,details
from .unflagged_check import coherent,accepts
from .unflagged_plan import (ARG,MASK,DW,LOG,SCAN,PRE,TEXT,ARMS,BLOCKS,ROOT,SOURCES,WEIGHTS,
                             plan,inputs,seed,scopes)
from .warper_assets import archive,examples,sources
from .warper_design import verify

CODE=("UNFLAGGED.md","unflagged.py","unflagged_plan.py","unflagged_assets.py","unflagged_call.py",
      "unflagged_check.py","unflagged_suite.py","unflagged_sites.csv","unflagged_sources.csv",
      "unflagged_weights.csv","nms_images.csv","nms_assets.csv","nms_assets.py","ggml.py",
      "framework.py","framework_data.py","ort.py","lanes.py","greedy_model.py","greedy_plan.py",
      "driver_graph.py","lm_inputs.py","warper_design.py","warper_call.py","warper_assets.py",
      "warper_documents.csv","warper_assets.csv","warper_sources.csv","warper_nodes.py",
      "framework_check.py","site_assets.py","score_path_call.py","locked.sh")


def metric(p,actual,ref,model):
    aligned=actual.shape==ref.shape and actual.dtype==ref.dtype
    assert aligned
    exact=torch.equal(actual,ref)
    valid=torch.isfinite(actual)
    # The masked-out probabilities in a top-p warper are exactly -inf.
    if p==SCAN and model:
        valid=valid | (actual.isneginf() & ref.isneginf())
    finite=bool(valid.all())
    result=dict(aligned=bool(aligned),finite=finite,exact=exact)
    if p==DW or p==LOG or (p==SCAN and not model):
        err=(actual.float()-ref.float()).abs()
        def val(v):
            x=float(v)
            return x if math.isfinite(x) else 1e30
        result.update(maximum=val(err.max()),
                      relative=val(torch.linalg.vector_norm(err)/torch.linalg.vector_norm(ref.float()).clamp_min(1e-12)))
        if p==DW:
            result["scaled"]=val((err/(.0002+.0002*ref.abs())).max())
        if p==LOG:
            result["normal"]=val((actual.exp().sum(-1)-1).abs().max())
        if (p==DW and model) or p==LOG:
            result["labels"]=torch.equal(actual.argmax(-1),ref.argmax(-1))
    result["ok"]=accepts(p,result,model)
    return result


def reference(p,values):
    out=[]
    for x,params,y in values:
        if p==SCAN:
            out.append(x.double().cumsum(-1).float())
        elif p==LOG:
            out.append(x.double().log_softmax(-1).float())
        elif p==DW:
            weight,stride,pad,dilate=params
            out.append(torch.nn.functional.conv2d(x.double(),weight.double(),stride=stride,padding=pad,
                                                 dilation=dilate,groups=x.size(1)).float())
        else:
            out.append(y)
    return out


def same(values,ref):
    return all(torch.equal(x,y) for x,y in zip(values,ref,strict=True))


def setting(run,c,r,net,tr,tokens,ops,handle):
    p,key=c["pr"],c["model"]
    start=sync_time()
    ids=inputs(key,r,c["batch"],c["context"])
    if p in TEXT:
        compute,intact,record=language(c,net,tokens)
    else:
        x=pixels(c,ids,net,tr).cuda().to(dtype=torch.float16 if c["dtype"]=="f16" else torch.float32)
        compute,intact,record=image(c,net,x)
    baseline=compute(native)
    observed,values=watch(c,compute)
    assert same(observed,baseline) and intact()
    features=details(values)
    gold=reference(p,values)
    tied=0
    if p==ARG:
        v=values[0][0]
        tied=int(((v==v.amax(dim=1,keepdim=True)).sum(1)>1).sum())
    want=tuple(gold) if p==LOG else baseline
    seq=run.order(scopes(key))
    run.write("case",c=c,ids=ids,input=record,sites=features,baseline=signature(baseline),
              instrumented=signature(observed),reference=signature(gold),tied=tied,sequence=seq)
    with ExitStack() as stack:
        graphs={}
        tests={}
        nodes={}
        for phase in seq:
            graphs[phase],tests[phase],nodes[phase]={},{},{}
            for arm in run.order(ARMS):
                app=Application(c,arm,phase,values,ops,handle,stack)
                call=app.function(compute,values)
                replay,output,traces=capture(call)
                tests[phase][arm]=app
                graphs[phase][arm]=replay,output
                nodes[phase][arm]=traces
        run.write("setup",traces=nodes,composition=coherent(nodes,key),seconds=sync_time()-start,
                  allocated=torch.cuda.max_memory_allocated(),hw=telemetry())

        def check(phase,stage):
            model=phase in ("first","full")
            checks={}
            for a in ARMS:
                instance=tests[phase][a]
                instance.poison()
                replay,outputs=graphs[phase][a]
                replay()
                if model:
                    expected=want
                else:
                    expected=gold[:len(outputs)]
                quality=[metric(p,x,y,model) for x,y in zip(outputs,expected,strict=True)]
                visible=all(bool(torch.isfinite(x).all()) for x in instance.out[:instance.expected])
                checks[a]=dict(quality=quality,guards=instance.intact(values),written=visible,
                               digest=signature(outputs))
            ok=all(q["guards"] and q["written"] and all(z["ok"] for z in q["quality"]) for q in checks.values())
            ok=ok and checks["old"]["digest"]==checks["aa"]["digest"]
            valid_inputs=intact() and details(values)==features
            run.write("check",phase=phase,stage=stage,checks=checks,inputs=bool(valid_inputs),valid=bool(ok and valid_inputs))
            return ok and valid_inputs

        initial=[check(phase,"before") for phase in seq]
        if not all(initial):
            return False
        if r!=3:
            for phase in seq:
                prep="evict" if phase in ("local","site") else None
                run.bench({a:graphs[phase][a][0] for a in ARMS},phase,blocks=BLOCKS,prep=prep)
            final=[check(phase,"after") for phase in seq]
            if not all(final):
                return False
    return True


@torch.inference_mode()
def main(p,key,r,folder):
    assert r!=3 or folder.resolve()!=ROOT.resolve()
    assert read(SOURCES)==list(src())
    weights=list(fingerprints())
    assert read(WEIGHTS)==[{k:str(v) for k,v in q.items()} for q in weights]
    cases=plan(p,key,r)
    with session(folder/f"{p}-{key}-{r}.jsonl.gz",seed(p,key,r),[str(HERE/f) for f in CODE]) as run:
        upstream,ops=load_pair(p)
        if p in TEXT:
            assets,source=verify()
            assert source==list(sources())
            records=archive(key)
            assert [x for x in assets if x["model"]==key]==[{k:str(v) for k,v in q.items()} for q in records]
            docs=examples(key,r)
            tokens=[docs[i][j] for i,j in selections(key,r)]
            net=language_model(key,torch.float16).cuda()
            assert net.config._attn_implementation=="sdpa"
            tr=None
        else:
            net,tr=network(key)
            # Make the lower-precision copy from the original FP32 checkpoint.
            # Model order must never round the FP32 weights via half.
            variants={"f32":net.cuda()}
            if any(q["dtype"]=="f16" for q in cases):
                variants["f16"]=deepcopy(net).half()
            source=list(src())
            records=[t for t in weights if t["model"]==key]
            if not records:
                records=[t for t in read(HERE/"nms_assets.csv") if t["source"]==key]
            tokens=None
        with fw.dnn(torch.cuda.current_stream().cuda_stream) as (handle,dnn):
            run.write("model",pr=p,model=key,run=r,smoke=r==3,upstream=upstream,weights=records,
                      sources=source,cases=cases,cudnn=dnn,torchvision=metadata.version("torchvision"))
            failures=[]
            for pos,c in enumerate(cases):
                run.tags=dict(pr=p,model=key,run=r,pos=pos,index=c["index"])
                print("start",p,key,r,pos,c["index"],flush=True)
                if p not in TEXT:
                    net=variants[c["dtype"]]
                torch.cuda.reset_peak_memory_stats()
                start=sync_time()
                valid=setting(run,c,r,net,tr,tokens,ops,handle)
                run.write("finish",valid=bool(valid),seconds=sync_time()-start,hw=telemetry())
                if not valid:
                    failures.append(pos)
                    print("invalid",p,key,r,c["index"],flush=True)
                run.tags={}
                gc.collect()
                torch.cuda.empty_cache()
            run.write("complete",failures=failures,hw=telemetry())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",type=int,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--run",type=int,choices=range(4),required=True)
    parser.add_argument("--out",type=Path,default=ROOT)
    a=parser.parse_args()
    main(a.pr,a.model,a.run,a.out)
