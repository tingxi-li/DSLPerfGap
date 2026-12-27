"""Run all comparisons for one CoaT checkpoint. Do not run concurrently."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
from importlib import metadata
from itertools import product
from pathlib import Path

import torch

from experiments.pilot.common import compare, session, sync_time, telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .build import HERE,RESULTS
from .coat_assets import pretrained
from .coat_binding import (Forward, capture, apply, encoded, intact, invoke, observe, pack, prepare,
                           unpack, verify_call)
from .coat_design import (FULL, KERNEL, LAYOUTS, MODELS, P, REPS, SCOPES, assign, check, entry,
                          images, seed, sites, spec, work)
from .framework import FILES, dnn, manifest
from .framework_data import KIND
from .fw_dispatch_build import manifest as variants
from .lm_inputs import signature
from .site_assets import images as pixels

CODE=FILES+("COAT.md","coat.py","coat_design.py","coat_sites.csv","coat_weights.csv",
            "coat_binding.py","coat_assets.py","site_assets.py","fw_dispatch_build.py",
            "fw_variant.py","fw_variant_load.py","lm_inputs.py","../pilot/vision_assets.py")
ROOT=RESULTS/"coat"


def quality(q):
    details=[x["checks"]["y"] for x in q]
    result=dict(count=len(q),valid=all(x["valid"] for x in q),
                mass_ok=all(x["distribution"] for x in details),
                failed=[i for i,v in enumerate(q) if not v["valid"]])
    for k in ("peak","fraction","relative","mass"):
        result[k]=max([v[k] for v in details]) if all(v[k] is not None for v in details) else None
    return result


def local(run,states,smoke):
    outputs={}
    paired={}
    for phase in SCOPES:
        funcs={}
        for mode,arm in run.order(tuple(product(LAYOUTS,KERNEL))):
            z=states[mode]
            if phase=="bare":
                f=partial(invoke,z,arm,z["held"])
            else:
                f=partial(apply,z,arm,z["incoming"])
            z["outputs"][arm]["y"].fill_(torch.nan)
            f()
            # A bare capture includes the historical path only. Both layouts
            # in the packed capture include any required materialization.
            tag=mode+"-"+arm
            fn,value,nodes=capture(f)
            if phase=="bare":
                z["trace"][arm]=nodes
            funcs[tag]=fn
            outputs[tag,phase]=value
            paired[tag,phase]=nodes
        run.write("isolated",phase=phase,nodes={k:paired[k,phase] for k in funcs},
                  cfg={k:x["cfg"] for k,x in states.items()})
        paired[phase]=funcs,partial(local_verify,run,states,funcs,outputs,phase)
    for phase in run.order(SCOPES):
        actions,verify=paired[phase]
        verify("before")
        if not smoke:
            run.bench(actions,phase,blocks=31,prep="evict")
        verify("after")


def local_verify(run,states,funcs,outputs,phase,when):
    checks={}
    for layout in LAYOUTS:
        slot=states[layout]
        g=slot["cfg"]["g"]
        assert torch.equal(pack(slot["incoming"],g),slot["held"])
        values={}
        for side in run.order(KERNEL):
            key=layout+"-"+side
            slot["outputs"][side]["y"].fill_(torch.nan)
            value=outputs[key,phase]
            value.fill_(torch.nan)
            funcs[key]()
            u=value if phase=="bare" else pack(value,g)
            values[side]=u.clone()
            checks[key]=verify_call(slot,slot["held"],u)
            if phase=="packed":
                assert torch.equal(unpack(u,8,g),value)
        assert torch.equal(values["old"],values["aa"])
        assert torch.equal(values["new"],values["twin"])
        assert torch.equal(values["new"],values["x4"])
        assert torch.equal(pack(slot["incoming"],g),slot["held"])
    assert intact(states.values())
    run.write("check",phase=phase,stage=when,quality=checks,exact=True,intact=True)


def build_graphs(run,net,x,calls,states):
    outputs={}
    graphs={}
    other={}
    def evaluate(mode,arm):
        return Forward(calls,states[mode],arm).run(net,x)
    for mode,arm in run.order(tuple(product(LAYOUTS,FULL))):
        label=mode+"-"+arm
        want=evaluate(mode,arm)
        fn,value,nodes=capture(partial(evaluate,mode,arm))
        assert torch.equal(want,value)
        available=encoded(nodes)
        op=Counter()
        for i,z in enumerate(states[mode]):
            op.update(encoded(z["trace"][assign(arm,i)]))
        assert (op<=available) and other.setdefault(mode,available-op)==available-op
        run.write("graph",layout=mode,arm=arm,nodes=nodes,target=sum(op.values()),
                  non_target=sum(other[mode].values()),calls=len(calls))
        outputs[label]=value
        graphs[label]=fn
    return outputs,graphs


def compare_output(v,target):
    result=compare(v,target)
    result.update(top=bool((v.argmax(1)==target.argmax(1)).all()))
    return result


def request(run,graphs,outputs,net,x,batch,calls,states,smoke):
    x.copy_(batch)
    native=net(x)
    assert torch.all(torch.isfinite(native))
    direct={}
    checks={}
    def guarded():
        assert torch.equal(x,batch)
        assert intact([z for items in states.values() for z in items])
    for label in run.order(graphs):
        mode,arm=label.split("-")
        details=[]
        ref=Forward(calls,states[mode],arm,details).run(net,x)
        checks[label]=quality(details)
        assert len(details)==len(calls)
        direct[label]=ref
        outputs[label].fill_(torch.nan)
        graphs[label]()
        assert torch.equal(ref,outputs[label])
    for mode in LAYOUTS:
        out={a:direct[mode+"-"+a] for a in FULL}
        assert torch.equal(out["old"],out["aa"])
        assert torch.equal(out["new"],out["twin"])
        assert torch.equal(out["new"],out["x4"])
        run.write("logits",layout=mode,quality={a:checks[mode+"-"+a] for a in FULL},
                  reference={a:compare_output(v,native) for a,v in out.items()},
                  parent={a:compare_output(v,out["old"]) for a,v in out.items()},
                  outputs={a:signature([v]) for a,v in out.items()})
    guarded()
    run.write("matched",x=signature([x]),native=signature([native]),guard=True,
              layouts={a:compare_output(direct["split-"+a],direct["together-"+a]) for a in FULL})
    if not smoke:
        run.bench(graphs,"model",blocks=21)
    for label in run.order(graphs):
        assert torch.equal(outputs[label],direct[label])
        outputs[label].fill_(torch.nan)
        graphs[label]()
        assert torch.equal(outputs[label],direct[label])
    guarded()
    run.write("after",intact=True,exact=True)


def setting(run,net,model,pictures,b,t,stream,handle,smoke):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start=sync_time()
    net=net.to(device="cuda",dtype=KIND[t])
    calls=sites(model)
    tensors=[x[:b].to(device="cuda",dtype=KIND[t]) for x in pictures]
    x=tensors[0].clone()
    activations=observe(net,x,calls)
    states={mode:[] for mode in LAYOUTS}
    for q,k in zip(calls,activations,strict=True):
        run.tags.update(site=q["site"])
        run.write("key",shape=list(k.shape),stride=list(k.stride()),sha=signature([k]),
                  offset=k.data_ptr()%16,source=q["source"])
        slots={}
        for mode in LAYOUTS:
            c=spec(q,b,t,mode)
            z=prepare(q,c,k,stream,handle)
            slots[mode]=z
            states[mode].append(z)
        local(run,slots,smoke)
        run.tags.pop("site")
    run.write("prepared",elapsed_s=sync_time()-start,hw=telemetry())
    outputs,graphs=build_graphs(run,net,x,calls,states)
    run.write("captured",elapsed_s=sync_time()-start,hw=telemetry())
    for j in run.order(range(1 if smoke else REPS)):
        run.tags.update(request=j)
        request(run,graphs,outputs,net,x,tensors[j],calls,states,smoke)
        run.tags.pop("request")
    elapsed=sync_time()-start
    peak=torch.cuda.max_memory_allocated()
    run.write("end",elapsed_s=elapsed,peak=peak,hw=telemetry())
    print(model,run.tags["run"],b,t,"complete",round(elapsed,1),"peak MiB",round(peak/2**20),flush=True)


@torch.no_grad()
def main(model,r,smoke,dest):
    if smoke:
        r=3
        assert dest.resolve()!=ROOT.resolve()
    check()
    path=dest/f"{model}-{r}.jsonl.gz"
    initial=pretrained(model)
    cfg,pictures=pixels(initial,images(r),int(entry(model)["pixels"]))
    del initial
    with session(path,seed(model,r),[str(HERE/k) for k in CODE]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        builds=[t for t in (*manifest(),*variants(on_device=True)) if int(t["pr"])==P]
        with dnn(stream) as (handle,version):
            run.write("config",pr=P,model=model,run=r,smoke=smoke,ids=images(r),
                      weights=entry(model),corpus=CORPUS_HASH,cfg=cfg,timm=metadata.version("timm"),
                      calls=sites(model),builds=builds,cudnn=version)
            for t,b in work(model,r):
                run.tags=dict(pr=P,model=model,run=r,dtype=t,batch=b)
                print("start",model,r,b,t,flush=True)
                # Fresh FP32 checkpoint even if an earlier condition used FP16.
                setting(run,pretrained(model),model,pictures,b,t,stream,handle,smoke)
        run.tags={}
        run.write("complete",count=len(work(model,r)),hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--model",required=True,choices=MODELS)
    cli.add_argument("--run",type=int,choices=(0,1,2))
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    if not a.smoke and a.run is None:
        cli.error("Specify --run")
    main(a.model,a.run,a.smoke,a.out)
