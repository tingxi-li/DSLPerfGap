"""Matched ONNX Runtime sessions and local calls from the exact model buffers."""
from argparse import ArgumentParser
from collections import Counter
import ctypes as ct
from contextlib import ExitStack
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
from experiments.pilot.common import session,sync_time,telemetry

from .build import HERE,RESULTS
from .ggml import launches
from .graph_nodes import runtime as cuda_api,checked
from .zoo_assets import ZOO,runtime,MODELS
from .zoo_design import (SITES,BLOCKS,COPIES,LOCAL,SETTINGS,menu,arms,order,choices,
                         seed,graph_key)
from .zoo_graph import verified,open_model,Call,inputs,observe,check_numpy
from .zoo_inputs import identity,fingerprint
from .zoo_overlay import Bridge,SHARED,edit_model,isolated
from .zoo_profile import FILES as SHARED_FILES

FILES=(*SHARED_FILES,"zoo_bridge.cpp","zoo_overlay.py","zoo_build.py","zoo_replay.py",
       "ZOO_REPLAY.md","ort.py","ggml.py","graph_nodes.py","ort_bind.py","ort_build.py",
       "rollback_build.py","ort_entry.cuh","ort_common.cuh")
WARM=3


def profiles(i,r,folder,encoder,bridge):
    b,s=graph_key(i)
    xs,hashes=inputs(i,r,0,b,s,encoder)
    with TemporaryDirectory(dir=folder) as tmp:
        stock=open_model(verified(i),trace=Path(tmp)/"original")
        before,x=observe(stock,xs)
        del stock
        tmpmodel=folder/"wrapped.onnx"
        sites=edit_model(i,before,tmpmodel)
        assert len(sites)==SITES[i]
        bridge.reset()
        custom=open_model(tmpmodel,trace=Path(tmp)/"wrapped",custom=SHARED)
        after,y=observe(custom,xs)
        counts=bridge.trace(len(sites))
        del custom
        checks=check_numpy(x,y)
        assert all(u["close"] for u in checks)
        assert all(v["calls"]==1 for v in counts)
    return tmpmodel,dict(before=before,after=after,sites=sites,counts=counts,
                         checks=checks,hashes=hashes,batch=b,size=s)


def copy_nodes(graph):
    # Identity-only captures legitimately contain no CUDA kernels.
    cuda=cuda_api()
    handle=graph.raw_cuda_graph()
    count=ct.c_size_t()
    checked(cuda.cudaGraphGetNodes(handle,None,ct.byref(count)))
    nodes=(ct.c_void_p*count.value)()
    checked(cuda.cudaGraphGetNodes(handle,nodes,ct.byref(count)))
    result=[]
    for node in nodes:
        kind=ct.c_int()
        checked(cuda.cudaGraphNodeGetType(node,ct.byref(kind)))
        assert kind.value==1
        result.append(dict(kind=kind.value))
    return result


def micro(run,x,ref,meta,k,smoke):
    with ExitStack() as stack:
        pins,guards=[],[]
        original=x.clone()
        direct={}
        for name in LOCAL:
            direct[name]=isolated(stack,x,meta,name,guards,pins)

        def check(label):
            valid=all(torch.equal(y,ref) for _,y in direct.values())
            guards_ok=all((g==25).all().item() for g in guards)
            intact=torch.equal(x,original)
            run.write("check",scope="site",site=k,stage=label,
                      intact=intact,guards=guards_ok,exact=valid,
                      valid=valid and guards_ok and intact)
            assert valid and guards_ok and intact

        def poison():
            for _,y in direct.values():
                y.fill_(-1)

        poison()
        for name in run.order(LOCAL):
            for _ in range(3):
                direct[name][0]()
        check("initial")
        for copies in run.order([1,COPIES]):
            poison()
            sync_time()
            replays={}
            nodes={}
            for name in run.order(LOCAL):
                call=direct[name][0]
                graph=torch.cuda.CUDAGraph(keep_graph=True)
                graph.capture_begin()
                for _ in range(copies):
                    call()
                graph.capture_end()
                graph.instantiate()
                seq=copy_nodes(graph) if x.numel()==ref.numel() else launches(graph)
                assert len(seq)==copies and all(z==seq[0] for z in seq)
                nodes[name]=seq[0]
                replays[name]=graph.replay
                graph.replay()
            check("captured"+str(copies))
            run.write("local",site=k,copies=copies,nodes=nodes)
            poison()
            if not smoke:
                run.bench(replays,"site",blocks=31,prep="evict" if copies==1 else None,
                          site=k,copies=copies)
            else:
                for f in replays.values():
                    f()
            check("timed"+str(copies))


def identical(xs,ys):
    pairs=list(zip(xs,ys,strict=True))
    return all(torch.equal(x,y) for x,y in pairs)


def equivalent(xs,ys):
    for x,y in zip(xs,ys,strict=True):
        if x.shape!=y.shape or x.dtype!=y.dtype:
            return False
        if not x.is_floating_point():
            if not torch.equal(x,y):
                return False
            continue
        for a,b in zip(x.flatten().split(2**22),y.flatten().split(2**22),strict=True):
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                return False
            if not torch.equal(a,b) and not torch.allclose(a,b,atol=1e-4,rtol=1e-4):
                return False
    return True


def timing(run,stock,alt,bridge,i):
    labels=arms(i)
    n=SITES[i]
    schedule=[run.order(labels) for _ in range(BLOCKS)]
    times={k:[] for k in labels}
    bridge.reset()
    for _ in range(WARM):
        for name in run.order(labels):
            if name=="stock":
                stock.run()
            else:
                bridge.use(name,n)
                alt.run()
    bridge.reset()
    start=sync_time()
    for row in schedule:
        for name in row:
            if name=="stock":
                call=stock
            else:
                bridge.use(name,n)
                call=alt
            torch.cuda.synchronize()
            t0=perf_counter_ns()
            call.run()
            t1=perf_counter_ns()
            times[name].append((t1-t0)/1000)
    duration=sync_time()-start
    meta=bridge.trace(n)
    for k,site in enumerate(meta):
        expected=Counter(choices(a,n)[k] for a in labels if a!="stock")
        assert site["calls"]==BLOCKS*(len(labels)-1)
        assert site["hist"]==[BLOCKS*expected[j] for j in range(3)]
    run.write("time",phase="model",inner=1,prep="warm",samples=times,order=schedule,
              wall_s=duration,hw=telemetry(),counts=meta)


def poison(buffers):
    for x in buffers:
        x.fill_(float("nan") if x.is_floating_point() else -2020202)


def trial(run,i,r,j,b,s,encoder,stock,wrapped,sites,bridge,seen,smoke):
    xs,hashes=inputs(i,r,j,b,s,encoder)
    native=Call(stock,xs).allocate()
    poison(native.buffers)
    native.run()
    y=[x.clone() for x in native.validate()]
    alt=Call(wrapped,xs).allocate([tuple(x.shape) for x in y],reuse=native.buffers)
    shape_key=(b,s)
    level=None
    sites_meta=None
    xs_saved=None
    replicated=[]
    for arm in LOCAL:
        poison(native.buffers)
        meta,copies=bridge.copy(alt,sites,arm)
        values=alt.validate()
        same=identical(values,y)
        is_close=equivalent(values,y)
        if arm=="old":
            level=[x.clone() for x in values]
            xs_saved=copies
            sites_meta=meta
        exact=identical(level,values) and all(torch.equal(u,v) and torch.equal(a,c)
                      for (u,a),(v,c) in zip(xs_saved,copies,strict=True))
        valid=exact and is_close
        assert all(all(z[key]==base[key] for key in ("shape","out","repeats","xmod","ymod"))
                   for z,base in zip(meta,sites_meta,strict=True))
        replicated.append(dict(arm=arm,exact=exact,same=same,close=is_close,valid=valid))
        assert valid,(i,arm,b,s,j)
    keys=[fingerprint(x.cpu().numpy()) for x,_ in xs_saved]
    first=shape_key not in seen
    assert seen.setdefault(shape_key,keys)==keys
    run.write("check",scope="model",stage="before",ids=identity(i,r,j,b),hashes=hashes,
              valid=True,checks=replicated,local_inputs=keys,local_meta=sites_meta,
              output_shape=[list(v.shape) for v in y],first=first)
    if first:
        for k,(x,ref) in enumerate(xs_saved):
            micro(run,x,ref,sites_meta[k],k,smoke)
    if not smoke:
        timing(run,native,alt,bridge,i)
    final=[]
    for arm in run.order(arms(i)):
        poison(native.buffers)
        if arm=="stock":
            native.run()
            ok=identical(y,native.validate())
        else:
            bridge.use(arm,len(sites))
            alt.run()
            ok=identical(level,alt.validate())
        final.append(dict(arm=arm,exact=ok))
    valid=all(x["exact"] for x in final)
    run.write("check",scope="model",stage="after",checks=final,valid=valid,hw=telemetry())
    assert valid


def replay(args):
    i,r=args.entry,args.run
    path=args.out/f"{i}-{r}.jsonl.gz"
    with session(path,seed(i,r),[HERE/s for s in FILES]) as run, TemporaryDirectory(dir=ZOO) as tmp:
        bridge=Bridge()
        run.write("configuration",builds=bridge.builds,pins=runtime(),settings=SETTINGS,
                  entry=i,run=r,smoke=args.smoke,blocks=BLOCKS,copies=COPIES,warm=WARM)
        encoder=open_model(verified(11)) if i==10 else None
        overlay,report=profiles(i,r,Path(tmp),encoder,bridge)
        run.write("profile",**report)
        stock=open_model(verified(i))
        wrapped=open_model(overlay,custom=SHARED)
        seen={}
        tasks=[(b,s,0) for b,s in menu(i)] if args.smoke else order(i,r)
        for n,(b,s,j) in enumerate(tasks):
            run.tags=dict(entry=i,run=r,position=n,batch=b,size=s,request=j)
            trial(run,i,r,j,b,s,encoder,stock,wrapped,report["sites"],bridge,seen,args.smoke)
            print(n,i,r,b,s,j,flush=True)
        run.tags={}
        run.write("complete",settings=len(seen),requests=len(tasks))
        del wrapped,stock,encoder
        gc.collect()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--entry",type=int,required=True,choices=MODELS)
    p.add_argument("--run",type=int,required=True,choices=range(3))
    p.add_argument("--out",type=Path,default=RESULTS/"zoo_replay")
    p.add_argument("--smoke",action="store_true")
    replay(p.parse_args())
