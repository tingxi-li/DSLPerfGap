"""J3d. Test controlled copy changes inside an otherwise fixed real T5 decoder."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as ct
from functools import partial
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
from experiments.pilot.common import session,sync_time,telemetry

from .build import HERE,RESULTS
from .design import read
from .ggml import launches
from .ort import PARAMS,guarded,launch
from .ort_build import digest
from .spread_build import MANIFEST,binary
from .spread_design import CANDIDATES,ENTRY,LOCAL,MODEL,SLOTS,order,seed
from .zoo_assets import ZOO,runtime
from .zoo_design import BLOCKS,NAMES,SETTINGS
from .zoo_graph import Call,verified,open_model,inputs
from .zoo_inputs import fingerprint,identity
from .zoo_overlay import Bridge,SHARED,I,P,typed,implementation
from .zoo_replay import (FILES as BASE_FILES,WARM,profiles,identical,equivalent,poison)

FILES=(*BASE_FILES,"spread_build.py","spread_design.py","spread.py","SPREAD.md")


def wire(arm):
    # Bridge.copy also checks the per-slot histograms using the bridge's
    # three original names. Rebind slots by integer and preserve these IDs.
    return NAMES[SLOTS[arm]]


def connect():
    b=Bridge()
    rows=read(RESULTS/MANIFEST)
    assert [z["arm"] for z in rows]==list(CANDIDATES)
    libs={"merged":implementation(8,"new")}
    libs["aa"]=libs["merged"]
    for row in rows:
        name=row["arm"]
        path=binary(name)
        assert digest(path.read_bytes())==row["compiled"]
        op=ct.CDLL(str(path),mode=ct.RTLD_LOCAL)
        typed(op.ort_setup,P,ct.POINTER(P),ct.POINTER(PARAMS))
        typed(op.ort_launch,I,P,P)
        typed(op.ort_destroy,None,P)
        libs[name]=op
    configure=typed(b.shared.study_endpoint,I,I,I,P,P,P)
    for name in MODEL:
        op=libs[name]
        assert not configure(8,SLOTS[name],op.ort_setup,op.ort_launch,op.ort_destroy)
    b.reset()
    return b,rows,libs


def micro(run,x,ref,meta,libs,smoke):
    guards=[]
    y=guarded(meta["out"],x.dtype,x.device,guards)
    assert x.data_ptr()%32==y.data_ptr()%32==meta["xmod"]==meta["ymod"]==0
    fields=PARAMS()
    for i,key in enumerate(("shape","out","repeats"),start=1):
        shape=meta[key]
        fields[i][0]=len(shape)
        for j,n in enumerate(shape):
            fields[i][1+j]=n
    original=x.clone()
    ptr=(P*2)(x.data_ptr(),y.data_ptr())
    stream=torch.cuda.current_stream().cuda_stream
    cmd={}
    fn={}
    with ExitStack() as stack:
        for arm in run.order(LOCAL):
            op=libs[arm]
            handle=op.ort_setup(ptr,ct.byref(fields))
            assert handle
            stack.callback(op.ort_destroy,handle)
            call=partial(launch,op,handle,stream)
            y.fill_(-100)
            for _ in range(WARM):
                call()
            assert torch.equal(y,ref)
            graph=torch.cuda.CUDAGraph(keep_graph=True)
            graph.capture_begin()
            call()
            graph.capture_end()
            graph.instantiate()
            cmd[arm],=launches(graph)
            fn[arm]=graph.replay
            y.fill_(-100)
            graph.replay()
            assert torch.equal(y,ref) and torch.equal(x,original)
            assert all(torch.all(t==25) for t in guards)
        run.write("launch",cmd=cmd,valid=True)
        if not smoke:
            run.bench(fn,"site",blocks=31,prep="evict")
        for arm in run.order(LOCAL):
            y.fill_(-100)
            fn[arm]()
            assert torch.equal(y,ref) and torch.equal(x,original)
            assert all(torch.all(t==25) for t in guards)
        run.write("validated",scope="site",valid=True)


def timed(run,edited,bridge):
    schedule=[run.order(MODEL) for _ in range(BLOCKS)]
    times={k:[] for k in MODEL}
    bridge.reset()
    for _ in range(WARM):
        for a in run.order(MODEL):
            bridge.use(wire(a),1)
            edited.run()
    bridge.reset()
    start=sync_time()
    for row in schedule:
        for a in row:
            bridge.use(wire(a),1)
            torch.cuda.synchronize()
            t0=perf_counter_ns()
            edited.run()
            t1=perf_counter_ns()
            times[a].append((t1-t0)/1000)
    duration=sync_time()-start
    meta,=bridge.trace(1)
    assert meta["calls"]==4*BLOCKS and meta["hist"]==[2*BLOCKS,BLOCKS,BLOCKS]
    run.write("time",phase="model",inner=1,prep="warm",samples=times,order=schedule,
              wall_s=duration,hw=telemetry(),record=meta)


def trial(run,r,j,b,s,encoder,native,wrapped,sites,bridge,libs,seen,smoke):
    xs,hashes=inputs(ENTRY,r,j,b,s,encoder)
    stock=Call(native,xs).allocate()
    poison(stock.buffers)
    stock.run()
    ref=[x.clone() for x in stock.validate()]
    edited=Call(wrapped,xs).allocate([tuple(x.shape) for x in ref],reuse=stock.buffers)
    checks=[]
    for a in MODEL:
        poison(stock.buffers)
        (meta,),((x,y),)=bridge.copy(edited,sites,wire(a))
        out=edited.validate()
        if a=="merged":
            level=[t.clone() for t in out]
            m,x0,y0=meta,x,y
        assert meta["last"]==SLOTS[a] and meta["width"]==8
        assert meta["xmod"]==meta["ymod"]==0
        assert all(m[key]==meta[key] for key in ("shape","repeats","out"))
        assert torch.equal(x0,x) and torch.equal(y0,y)
        assert identical(out,level) and equivalent(out,ref)
        checks.append(dict(arm=a,slot=meta["last"],exact=True,same=identical(out,ref)))
    first=(b,s) not in seen
    key=fingerprint(x0.cpu().numpy())
    assert seen.setdefault((b,s),key)==key
    run.write("check",valid=True,first=first,local=key,metadata=m,checks=checks,
              ids=identity(ENTRY,r,j,b),hashes=hashes)
    if first:
        micro(run,x0,y0,m,libs,smoke)
    if not smoke:
        timed(run,edited,bridge)
    for a in run.order(MODEL):
        poison(stock.buffers)
        bridge.use(wire(a),1)
        edited.run()
        assert identical(edited.validate(),level)
    run.write("validated",scope="model",valid=True,hw=telemetry())


def replay(args):
    r=args.run
    with session(args.out/f"t5-{r}.jsonl.gz",seed(r),[HERE/s for s in FILES]) as run, \
            TemporaryDirectory(dir=ZOO) as tmp:
        bridge,rows,libs=connect()
        run.write("configuration",original=bridge.builds,controls=rows,pins=runtime(),
                  settings=SETTINGS,run=r,smoke=args.smoke,blocks=BLOCKS,warm=WARM,slots=SLOTS)
        encoder=open_model(verified(11))
        overlay,trace=profiles(ENTRY,r,Path(tmp),encoder,bridge)
        run.write("profile",**trace)
        native=open_model(verified(ENTRY))
        wrapped=open_model(overlay,custom=SHARED)
        seen={}
        tasks=order(r,args.smoke)
        for n,(b,s,j) in enumerate(tasks):
            run.tags=dict(run=r,position=n,batch=b,size=s,request=j)
            trial(run,r,j,b,s,encoder,native,wrapped,trace["sites"],bridge,libs,seen,args.smoke)
            print(n,r,b,s,j,flush=True)
        run.tags={}
        run.write("complete",settings=len(seen),requests=len(tasks))
        del native,wrapped,encoder
        gc.collect()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,required=True,choices=range(3))
    p.add_argument("--out",type=Path,default=RESULTS/"spread")
    p.add_argument("--smoke",action="store_true")
    replay(p.parse_args())
