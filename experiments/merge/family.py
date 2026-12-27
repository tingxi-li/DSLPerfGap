"""K2c. Interleave both storage choices and both histories in each model block."""
from argparse import ArgumentParser
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .aten import fingerprint,load
from .build import HERE,RESULTS
from .family_assets import info,network,resources
from .family_call import Deploy
from .family_design import ARMS,BLOCKS,LAYOUTS,activation,order,seed,sequence,verify_graph
from .family_frame import selected
from .flat_assets import BATCHES,indices
from .flat_call import graph,score
from .flat_design import CHANGE,TOL
from .site_assets import images

FILES=("family.py","family_call.py","family_assets.py","family_design.py","family_frame.py",
       "family_frame.csv","family_params.csv","family_sites.csv","family_weights.csv","FAMILY.md",
       "FAMILY_SELECTION.md","flat_assets.py","flat_design.py","flat_call.py","site_assets.py",
       "aten.py","aten_extract.py","aten_build.py","aten_frame.py","aten_revisions.csv",
       "ggml.py","graph_nodes.py","driver_graph.py","GRAPH_DRIVER.md","../pilot/vision_assets.py")


def sample(run,d,x,image,i,ids,graphs,held,plan,smoke):
    run.tags["request"]=i
    x.copy_(image)
    token=fingerprint(x)
    references={t:d.stock_output(x,t) for t in LAYOUTS}
    assert all(y.shape==(len(ids),1000) and y.dtype==torch.float32 for y in references.values())
    direct={}
    for arm in run.order(ARMS):
        y,calls=d.trace(arm,x)
        assert calls==plan[activation(arm)]
        direct[arm]=y
        graphs[arm]()
    before={a:bool(torch.equal(direct[a],held[a])) for a in ARMS}
    assert all(before.values())
    assert all(torch.equal(direct[k+"_aa"],direct[k+"_old"]) for k in ("n","p"))
    checks={}
    for a in ARMS:
        y=direct[a]
        checks[a]=dict(own=score(y,direct[a[0]+"_old"],"fp32"),
                       stock=score(y,references[activation(a)],"fp32"),
                       native=score(y,references["native"],"fp32"))
    run.write("output",ids=ids,sha=token,hashes={k:fingerprint(y) for k,y in direct.items()},
              references={k:fingerprint(y) for k,y in references.items()},
              layout_check=score(references["packed"],references["native"],"fp32"),
              before=before,checks=checks)
    if smoke:
        for a in run.order(ARMS):
            graphs[a]()
    else:
        run.bench(graphs,"full",blocks=BLOCKS)
    after={a:bool(torch.equal(direct[a],held[a])) for a in ARMS}
    assert all(after.values()) and token==fingerprint(x)
    ok=all(z["accepted"] for q in checks.values() for z in q.values())
    run.write("check",after=after,intact=True,valid=ok)
    run.tags.pop("request")
    return ok


def setting(run,d,pixels,key,r,b,smoke):
    start=sync_time()
    run.tags=dict(model=key,batch=b,run=r)
    flow=[0] if smoke else sequence(key,r,b)
    ids=indices(r,b)
    xs={j:pixels[j][:b].to(device="cuda") for j in flow}
    x=xs[0].clone()
    with d.activate():
        plans={}
        for t in LAYOUTS:
            _,plans[t]=d.trace(t[0]+"_old",x)
        run.write("traces",plan=plans,requests=flow)
        graphs,held,nodes={},{},{}
        for arm in run.order(ARMS):
            d.set(arm)
            graphs[arm],held[arm],nodes[arm]=graph(partial(d.net,x))
        paths=verify_graph(nodes,plans)
        run.write("capture",nodes=nodes,paths=paths)
        failed=[j for j in flow if not sample(run,d,x,xs[j],j,ids[j],graphs,held,plans,smoke)]
    assert d.book.intact()
    run.write("end",elapsed=sync_time()-start,hw=telemetry(),failures=failed,intact=True)
    run.tags={}
    return failed


@torch.no_grad()
def main(args):
    key,r=args.model,args.run
    builds,ops=load(CHANGE)
    preset=selected()[key]
    with session(args.out/f"{key}-{r}.jsonl.gz",seed(key,r),[HERE/f for f in FILES]) as run:
        net=network(key)
        conf,pixels=images(net,indices(r,max(BATCHES)),int(preset["pixels"]))
        run.write("configuration",model=key,run=r,smoke=args.smoke,builds=builds,definition=preset,
                  record=info(key),resources=resources(key),corpus=CORPUS_HASH,tolerance=TOL,preprocess=conf,
                  packages={k:version(k) for k in ("timm","safetensors","torchvision","pillow","pyarrow")})
        d=Deploy(net.to(device="cuda"),key,ops)
        count=0
        for b in order(key,r):
            torch.cuda.empty_cache()
            failed=setting(run,d,pixels,key,r,b,args.smoke)
            print("Setting",key,r,b,"outside tolerance",failed,flush=True)
            count+=len(failed)
        run.write("complete",n=len(BATCHES),failures=count)
        print("Complete",key,r,len(BATCHES),"requests outside tolerance",count)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",choices=list(selected()),required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"family")
    main(p.parse_args())
