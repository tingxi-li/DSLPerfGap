"""Historical OneFlow and Paddle comparisons on captured classifier activations."""
from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_design import weights
from .build import HERE,RESULTS
from .framework import dnn,manifest
from .framework_data import KIND
from .site_assets import images
from .vision_ops import imagesize,pretrained
from .vtrace_call import Trial,gold,stamp,substitute,key
from .vtrace_design import (PHASES,check,config,indices,models,seed,sequence,settings,
                            synthetic)
from .vtrace_observe import observe

ROOT=RESULTS/"vtrace"
FILES=("VTRACE.md","vtrace.py","vtrace_call.py","vtrace_design.py","vtrace_observe.py",
       "vtrace_sites.csv","vision_ops.csv","vision_ops.py","framework_frame_protocol.sha256",
       "framework_grid_protocol.sha256","framework_exec_protocol.sha256","bias_protocol.sha256",
       "framework.py","framework_data.py","framework_design.py","framework_build.py","driver_graph.py",
       "graph_nodes.py","lm_inputs.py","bias_design.py","site_assets.py","family_assets.py","flat_assets.py",
       "flat_catalog.py","family_frame.csv","flat_resources.csv","family_weights.csv",
       "locked.sh","../pilot/vision_assets.py")


def replay(run,c,inputs,handle,stream,smoke,counters):
    start=sync_time()
    objects={}
    status={}
    for src in run.order(inputs):
        obj=Trial(c,inputs[src],handle,stream)
        rec=obj.start(run)
        if rec["status"]=="ready":
            objects[src]=obj
        status[src]=rec
        counters[rec["status"]]+=1
    if len(objects)==2:
        x,y=objects.values()
        assert all(key(x.nodes[a])==key(y.nodes[a]) for a in x.nodes)
    run.write("trial",params=c,reports=status,setup_s=sync_time()-start)
    assert all(v["guards"] and v["intact"] for v in status.values())
    if objects and not smoke:
        funcs={src+"_"+a:f for src,v in objects.items() for a,f in v.warm.items()}
        for phase in run.order(PHASES):
            for z in objects.values():
                z.poison()
            run.bench(funcs,phase,prep=PHASES[phase],blocks=31)
            valid={name:obj.valid() for name,obj in objects.items()}
            run.write("checked",phase=phase,valid=valid)
            assert all(all(rec.values()) for rec in valid.values())
    run.write("finish",total_s=sync_time()-start)


def workload(run,group,site,tests,actual,r,dt,b,smoke,stream,handle,counters):
    original=actual.get(site["site"])
    if original is None:
        num=len(tests)*(1+site["example"])
        counters["missing"]+=num
        run.write("missing",site=site["site"],affected=num)
        return
    start=sync_time()
    data={"real":original}
    if site["example"]:
        data["control"]=substitute(original,synthetic(site,r,dt,b))
    inputs={k:(feed,*gold(site["op"],feed)) for k,feed in data.items()}
    run.write("site",site=site["site"],synthetic=synthetic(site,r,dt,b),
              hashes={k:stamp(x) for k,x in data.items()},prepare_s=sync_time()-start)
    for pos,pr in enumerate(tests):
        run.tags.update(site=site["site"],pr=pr,position=pos)
        replay(run,config(site,pr,dt,b),inputs,handle,stream,smoke,counters)
    run.tags=group.copy()
    run.write("done_site",site=site["site"],elapsed=sync_time()-start)


def observe_settings(run,model,r,dt,b,net,screen,smoke,stream,handle,counters):
    start=sync_time()
    image=screen[:b].to(device="cuda",dtype=KIND[dt])
    group=dict(model=model,run=r,dtype=dt,batch=b)
    run.tags=group.copy()
    # These two ConViT variants construct unregistered coordinate tensors
    # in the default floating point format. Keep them in the model dtype.
    special=model in ("g01p","g01n") and dt=="f16"
    default=torch.get_default_dtype()
    assert default==torch.float32
    if special:
        torch.set_default_dtype(torch.float16)
    try:
        result,observed=observe(net,image,model,dt,b)
    finally:
        if special:
            torch.set_default_dtype(default)
    coords=[]
    if special:
        for m in net.modules():
            if type(m).__name__=="GPSA":
                old=m.rel_indices
                alternate=m.get_rel_indices(old.shape[1])
                coords.append(old.dtype==torch.float16 and alternate.dtype==torch.float32
                              and torch.equal(old.float(),alternate))
        assert coords and all(coords)
    result.update(coordinates=coords,default_half=special)
    targets=sequence(model,r,dt,b)
    run.write("observed",**result,sites=len(observed),expected=len(targets))
    for site,tests in targets:
        workload(run,group,site,tests,observed,r,dt,b,smoke,stream,handle,counters)
    elapsed=sync_time()-start
    run.write("complete_setting",peak=torch.cuda.max_memory_allocated(),elapsed=elapsed,hw=telemetry())
    print(model,r,dt,b,len(observed),"/",len(targets),"seconds",round(elapsed,2),dict(counters),flush=True)


@torch.no_grad()
def main(model,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    check()
    libraries=manifest()
    net=pretrained(model)
    cfg,xs=images(net,[indices(r)],imagesize(model))
    del net
    with session(folder/f"{model}-{r}.jsonl.gz",seed(model,r),[str(HERE/z) for z in FILES]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        statuses=Counter()
        with dnn(stream) as (handle,dnn_version):
            run.write("model",model=model,run=r,smoke=smoke,cudnn=dnn_version,corpus=CORPUS_HASH,
                      images=indices(r),timm=version("timm"),config=cfg,pixels=imagesize(model),
                      weights=weights(model),libraries=libraries)
            for dt,b in settings(model,r):
                torch.cuda.reset_peak_memory_stats()
                # New instance for every setting, including caches populated by the forward.
                net=pretrained(model).to(device="cuda",dtype=KIND[dt]).eval()
                observe_settings(run,model,r,dt,b,net,xs[0],smoke,stream,handle,statuses)
                del net
        run.tags={}
        run.write("complete",statuses=dict(statuses),hw=telemetry())
        print("complete",model,r,dict(statuses),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--model",choices=models(),required=True)
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.model,a.run,a.smoke,a.out)
