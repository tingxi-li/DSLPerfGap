"""K4b. Observe two GroupNorm PRs on paired stock images and width stress cases."""
from argparse import ArgumentParser
import gc
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.common import compare,session,sync_time,telemetry
from .aten import fingerprint,load,same
from .build import HERE,RESULTS
from .group import load_api
from .guard_assets import frames
from .guard_call import Trial,symbols
from .guard_design import ARMS,FULL,MODELS,PHASES,inputs,order,requests,seed
from .site_assets import model_info,vision_model

FILES=("GUARD_FOCUS.md","guard.py","guard_design.py","guard_call.py","guard_assets.py","guard_sites.csv",
       "guard_requests.csv","GUARD.md","joint_block.py","joint_design.py","group.py","driver_graph.py",
       "site_assets.py","aten.py","aten_build.py")
PR=46170


def make(run,trial,x,site=None):
    names=ARMS if site else FULL
    compiled={a:trial.make(a,x,site) for a in run.order(names)}
    replays={a:g[0] for a,g in compiled.items()}
    values={a:g[1] for a,g in compiled.items()}
    info={a:g[2] for a,g in compiled.items()}
    return replays,values,info


def metric(y,ref,classification):
    t=compare(y,ref,1e-4)
    t["matches"]=int((y.argmax(-1)==ref.argmax(-1)).sum()) if classification else 0
    t["n"]=len(y) if classification else 0
    return t


def reference(x,m):
    z=x.contiguous().double()
    q=z.view(x.size(0),m.num_groups,-1)
    vv,mu=torch.var_mean(q,-1,correction=0)
    inv=(vv+m.eps).rsqrt()
    out=((q-mu.unsqueeze(-1))*inv.unsqueeze(-1)).view_as(z)
    shape=(1,-1)+tuple(1 for _ in range(x.ndim-2))
    y=out*m.weight.double().view(shape)+m.bias.double().view(shape)
    return [v.float() for v in (y,mu,inv)]


def local(run,trial,idx,smoke):
    x,site=trial.samples[idx]
    original=x.clone()
    oracle=reference(x,trial.mods[site["name"]])
    f,values,meta=make(run,trial,x,site)
    results={a:[compare(y,z,1e-4) for y,z in zip(v,oracle,strict=True)] for a,v in values.items()}
    baseline={a:[v.clone() for v in group] for a,group in values.items()}
    assert same(values["aa"],values["old"]) and same(values["l_aa"],values["l_old"])
    phases=run.order(("evict","repeat"))
    run.write("local",slot=idx,site=site["site"],source=fingerprint(x),launch=meta,quality=results,order=phases)
    for phase in phases:
        for vals in values.values():
            for t in vals:
                t.fill_(torch.nan)
        if smoke:
            for a in run.order(f):
                f[a]()
        else:
            run.bench(f,phase,blocks=PHASES[phase],prep=phase,inner=(8 if phase=="repeat" else 1),slot=idx)
        assert torch.equal(original,x) and all(same(baseline[a],v) for a,v in values.items())
    run.write("repeat",slot=idx,ok=True)


def setting(run,trial,data,ledger,r,smoke):
    t0=sync_time()
    q=trial.q
    i=q["index"]
    order_ids=requests(q,r)
    x=data[i,order_ids[0]].cuda()
    native=trial.trace(x)
    slots=run.order(range(len(trial.samples)))
    run.write("trace",q=q,plan=trial.plan,slots=slots,request=order_ids[0],sha=fingerprint(x))
    for pos in slots:
        local(run,trial,pos,smoke)
    trial.samples.clear()
    gc.collect()
    torch.cuda.empty_cache()
    f,ys,meta=make(run,trial,x)
    run.write("model",launch=meta)
    for j in order_ids[:1] if smoke else order_ids:
        x.copy_(data[i,j])
        source=ledger[i,j]["sha"]
        assert fingerprint(x)==source
        if j!=order_ids[0]:
            native=trial.forward(x)
        for a in run.order(f):
            ys[a].fill_(torch.nan)
            f[a]()
        saved={a:v.clone() for a,v in ys.items()}
        assert torch.equal(ys["old"],ys["aa"]) and torch.equal(ys["l_old"],ys["l_aa"])
        classify=trial.k!="unet"
        output={a:dict(old=metric(y,ys["l_old" if a.startswith("l_") else "old"],classify),
                       stock=metric(y,ys["stock"],classify)) for a,y in ys.items()}
        stock=metric(ys["stock"],native,classify)
        run.write("output",request=j,source=source,checks=output,native=stock)
        if smoke:
            for a in run.order(f):
                f[a]()
        else:
            run.bench(f,"full",request=j,blocks=PHASES["full"])
        assert fingerprint(x)==source and all(torch.equal(v,saved[a]) for a,v in ys.items())
        run.write("after",request=j,ok=True)
    run.write("finish",peak=torch.cuda.max_memory_allocated(),elapsed=sync_time()-t0,hw=telemetry())


@torch.no_grad()
def main(args):
    k,r=args.model,args.run
    art,pt=load(PR)
    net=vision_model(k)
    batch=frames(k,r,net)
    ledger=inputs(k,r)
    assert all(fingerprint(x)==ledger[key]["sha"] for key,x in batch.items())
    sizes=order(k,r)
    with session(args.out/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/f for f in FILES]) as run:
        net.cuda().eval()
        ops,_,hashes=load_api()
        tags=symbols(pt)
        run.write("configuration",model=k,run=r,smoke=args.smoke,builds=art,hashes=hashes,
            source=model_info(k),symbols=tags,packages={v:version(v) for v in ("timm","torch","diffusers")})
        for p,q in enumerate(sizes):
            run.tags=dict(index=q["index"],model=k,position=p,run=r)
            torch.cuda.reset_peak_memory_stats()
            setting(run,Trial(k,net,q,pt,ops,tags),batch,ledger,r,args.smoke)
            print("setting",k,r,p+1,len(sizes),q["height"],q["width"],q["batch"],flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        run.tags={}
        run.write("complete",n=len(sizes))
        print("K4b done",k,r,len(sizes))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"guard")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
