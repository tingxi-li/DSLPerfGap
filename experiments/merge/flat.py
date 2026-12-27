"""K2b. Compare historical LayerNorm inside pretrained image classifiers."""
from argparse import ArgumentParser
from copy import deepcopy
from functools import partial
import gc
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import torch

from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .aten import TYPES,fingerprint,load
from .build import HERE,RESULTS
from .flat_assets import BATCHES,MODELS,PIXELS,indices,network,resources
from .flat_call import AddressBook,System,apply,graph,score
from .flat_design import (CHANGE,COMMON,COPY,DTYPES,FULL_BLOCKS,HOST_BLOCKS,LOCAL_BLOCKS,
                          SITE,TOL,arms,eager,exposed,info,order,requests,seed,validate_sequence)
from .site_assets import images

FILES=("flat.py","flat_design.py","flat_assets.py","flat_call.py","flat_catalog.py","FLAT.md",
       "flat_models.csv","flat_sites.csv","flat_resources.csv","site_assets.py","aten.py",
       "aten_build.py","aten_extract.py","aten_frame.py","aten_revisions.csv","ggml.py",
       "graph_nodes.py","driver_graph.py","GRAPH_DRIVER.md","../pilot/vision_assets.py")


def eager_host(run,system,x,direct,smoke):
    labels=COMMON
    held={}
    for _ in range(2):
        for a in run.order(labels):
            system.mark(a)
            held[a]=system.net(x)
    t=sync_time()
    samples={a:[] for a in labels}
    schedule=[run.order(labels) for _ in range(1 if smoke else HOST_BLOCKS)]
    for block in schedule:
        for a in block:
            system.mark(a)
            start=perf_counter_ns()
            held[a]=system.net(x)
            torch.cuda.synchronize()
            samples[a].append((perf_counter_ns()-start)/1000)
    if not smoke:
        run.write("time",phase="host",inner=1,prep="sync",order=schedule,samples=samples,
                  wall_s=sync_time()-t,hw=telemetry())
    assert all(torch.equal(y,direct[a]) for a,y in held.items())


def warm(calls):
    for fn in calls.values():
        fn()


def compare(held,expected):
    assert held.keys()==expected.keys()
    return {a:bool(torch.equal(v,expected[a])) for a,v in held.items()}


def check_site(run,system,j,dtype,smoke):
    start=sync_time()
    m,x,name=system.tensors[j]
    base=system.stock[name](x)
    saved=fingerprint(x)
    funcs={a:partial(apply,system.ops["old" if a=="aa" else a],x,m) for a in SITE}
    direct={a:f() for a,f in funcs.items()}
    assert torch.equal(direct["old"],direct["aa"])
    checks={a:score(y,base,dtype) for a,y in direct.items()}
    changed=score(direct["new"],direct["old"],dtype)
    run.write("site",slot=j,name=name,activation=saved,checks=checks,changed=changed)
    unaligned=exposed(system.key,name,system.layout)
    for phase in run.order(("single","steady")):
        copies=1 if phase=="single" else COPY
        cmd,held,replay={},{},{}
        for a in run.order(SITE):
            replay[a],held[a],cmd[a]=graph(funcs[a],copies)
            routes=cmd[a]
            two=a=="new" and unaligned
            assert routes["vector"]==copies*(not two)
            assert routes["moments"]==routes["affine"]==copies*two
        assert cmd["old"]==cmd["aa"]
        before=compare(held,direct)
        if smoke:
            warm(replay)
        else:
            run.bench(replay,phase,blocks=LOCAL_BLOCKS,prep="evict" if copies==1 else None,
                      copies=copies,slot=j)
        after=compare(held,direct)
        assert all(before.values()) and all(after.values())
        run.write("capture",slot=j,phase=phase,before=before,after=after,copies=copies,nodes=cmd)
    assert fingerprint(x)==saved
    run.write("site_end",slot=j,elapsed=sync_time()-start,intact=True)


def one_request(run,system,graphs,obs,x,v,idx,images_ids,reference,dtype,smoke):
    run.tags["request"]=idx
    x.copy_(v)
    saved=fingerprint(x)
    direct={}
    order=run.order(graphs)
    for a in order:
        system.mark(a)
        direct[a]=system.net(x)
        assert direct[a].shape==(x.size(0),1000)
        assert direct[a].dtype==v.dtype
        graphs[a]()
    assert torch.equal(direct["old"],direct["aa"])
    old={a:score(y,direct["old"],dtype) for a,y in direct.items()}
    stock={a:score(y,direct["stock"],dtype) for a,y in direct.items()}
    native=score(direct["stock"],reference,dtype)
    before=compare(obs,direct)
    assert all(before.values())
    run.write("output",ids=images_ids,sha=saved,native=native,old=old,stock=stock,
              output={a:fingerprint(y) for a,y in direct.items()},before=before)
    phases=["full","host"] if eager(dtype,system.layout) else ["full"]
    for phase in run.order(phases):
        if phase=="host":
            eager_host(run,system,x,direct,smoke)
        elif smoke:
            warm(graphs)
        else:
            run.bench(graphs,phase,blocks=FULL_BLOCKS)
    after=compare(obs,direct)
    assert all(after.values()) and fingerprint(x)==saved
    valid=all(z["accepted"] for g in (old,stock) for z in g.values())
    run.write("check",after=after,intact=True,valid=valid)
    run.tags.pop("request")
    return valid


def setting(run,key,r,pos,book,ops,pixels,dtype,b,layout,smoke):
    begin=sync_time()
    run.tags=dict(model=key,run=r,position=pos,dtype=dtype,batch=b,layout=layout)
    labels=arms(key,layout)
    test=[0] if smoke else requests(key,r,pos)
    rows=indices(r,b)
    xs={i:pixels[i][:b].to(device="cuda",dtype=TYPES[dtype]) for i in test}
    book.use("native")
    baseline={i:book.net(xs[i]).clone() for i in test}
    meta=book.use(layout)
    system=System(book,ops,layout)
    x=xs[0].clone()
    failures=[]
    with system.active(x):
        plan=system.plan()
        run.write("case",meta=meta,plan=plan,requests=test)
        for j in run.order(system.tensors):
            check_site(run,system,j,dtype,smoke)
        graphs,obs,cmd={},{},{}
        for a in run.order(labels):
            system.mark(a)
            graphs[a],obs[a],cmd[a]=graph(partial(book.net,x))
        summary=validate_sequence(plan,key,layout,cmd)
        run.write("setup",nodes=cmd,impact=summary)
        for i in test:
            if not one_request(run,system,graphs,obs,x,xs[i],i,rows[i],baseline[i],dtype,smoke):
                failures.append(i)
    assert book.check()
    run.write("end",elapsed=sync_time()-begin,failures=failures,intact=True,hw=telemetry())
    run.tags={}
    return failures


@torch.no_grad()
def main(args):
    key,r=args.model,args.run
    records,ops=load(CHANGE)
    cases=order(key,r)
    with session(args.out/f"{key}-{r}.jsonl.gz",seed(key,r),[HERE/f for f in FILES]) as run:
        master=network(key)
        config,pixels=images(master,indices(r,max(BATCHES)),PIXELS[key])
        run.write("configuration",model=key,run=r,smoke=args.smoke,builds=records,definition=info(key),
                  corpus=CORPUS_HASH,resources=resources(key),tolerance=TOL,preprocess=config,
                  packages={k:version(k) for k in ("timm","safetensors","torchvision","pillow","pyarrow")})
        books={dt:AddressBook(key,deepcopy(master).to(device="cuda",dtype=TYPES[dt])) for dt in DTYPES}
        failures=0
        for pos,(dtype,b,layout) in enumerate(cases):
            gc.collect()
            torch.cuda.empty_cache()
            error=setting(run,key,r,pos,books[dtype],ops,pixels,dtype,b,layout,args.smoke)
            print("Setting",key,r,pos,dtype,b,layout,"outside tolerance",error,flush=True)
            failures+=len(error)
        run.write("complete",cases=len(cases),failures=failures)
        print("Complete",key,r,len(cases),"requests outside tolerance",failures)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",required=True,choices=MODELS)
    p.add_argument("--run",type=int,required=True,choices=range(3))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"flat")
    main(p.parse_args())
