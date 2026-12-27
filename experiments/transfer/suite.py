"""Randomized paired A100 replay. The smoke process runs no timed comparisons."""
from argparse import ArgumentParser
import ctypes as C
import gzip
import json
from pathlib import Path

import torch

from experiments.pilot.common import session, sync_time, telemetry
from experiments.merge.driver_graph import launches
from . import build, layout
from .data import Batch
from .design import (CASES, RESULTS, ROUNDS, SCOPES, SMOKE, BLOCKS, arms, order,
                     seed, spec, sha)

FILES=("build.py","data.py","design.py","emit.py","lane.py","layout.py","split.py","tile.py",
       "upstream.py","suite.py","PLAN.md","screen.csv","settings.csv","pairs.csv","source_files.csv",
       "plan.sha256","search.csv")


def load(k,trace):
    library=C.CDLL(str(build.root(k)/("probe.so" if trace else "timer.so")),mode=C.RTLD_LOCAL)
    call=library.replay_step
    call.argtypes=[C.c_int]*5+[C.POINTER(C.c_void_p), C.c_void_p, C.c_void_p]
    call.restype=C.c_int
    return call


def invoke(fn,batch,a,stats=None):
    t=batch.key
    params=(C.c_void_p*len(batch.v))(*[x.data_ptr() for x in batch.v])
    arm,slot,width=layout.binding(a)
    rc=fn(arm,t["m"],t["extent"],slot,width,params,None if stats is None else stats.data_ptr(),
          torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError((t,a,rc))


def log_check(run,batch,a,phase,**fields):
    result=batch.check()
    run.write("test",index=batch.key["index"],arm=a,phase=phase,**fields,**result)
    assert result["valid"], (batch.key,a,phase,result)


def capture(batch,run,a,timer):
    batch.reset()
    invoke(timer,batch,a)
    sync_time()
    batch.reset()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    invoke(timer,batch,a)
    g.capture_end()
    g.instantiate()
    g.replay()
    sync_time()
    nodes=launches(g)
    log_check(run,batch,a,"capture",nodes=nodes)
    name=layout.confirm_graph(batch.key,a,nodes)
    return g.replay,name


def probe(batch,run,a,trace):
    # The symbol upload and the untimed kernel use the same default stream.
    batch.reset()
    t=batch.key
    n=layout.size(t,a)
    store=torch.zeros(n+512,device="cuda",dtype=torch.int32)
    store[:256].fill_(-18)
    store[-256:].fill_(97)
    sync_time()
    with torch.cuda.stream(torch.cuda.default_stream()):
        invoke(trace,batch,a,store[256:-256])
    sync_time()
    raw=store.cpu().numpy()
    assert (raw[:256]==-18).all() and (raw[-256:]==97).all()
    vec=raw[256:-256]
    log_check(run,batch,a,"probe")
    meta=layout.inspect(t,a,vec)
    run.write("trace",index=t["index"],arm=a,raw=layout.pack(vec),**meta)


def prepare(batch,run,timer,trace):
    t=batch.key
    run.write("input",config=t,seed=batch.seed,tensors=batch.meta,rewind=batch.mutable)
    calls={}
    names={}
    for a in run.order(arms(t["case"],t["panel"])):
        play,name=capture(batch,run,a,timer)
        if layout.needed(t,a):
            probe(batch,run,a,trace)
        names[a]=name
        calls[a]=play
    assert names["old"]==names["aa"]
    assert len({value for key,value in names.items() if layout.binding(key)[0]==3})<=1
    return calls


def timed(run,k,r,scope,rows):
    sequence=order(k,r,scope)
    calls={f"{i}:{a}": (x.rewind,fn) for i,(x,graphs) in rows.items() for a,fn in graphs.items()}
    count=BLOCKS*len(calls)
    while len(run.events)<count:
        pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
        for item in pair:
            item.record()
        run.events.append(pair)
    for _ in range(3):
        for name in run.order(calls):
            reset,play=calls[name]
            if reset:
                reset()
            play()
    sync_time()
    hw_begin=telemetry()
    start=sync_time()
    torch.cuda._sleep(10000000)
    pos=0
    for block in sequence:
        for name in block:
            reset,play=calls[name]
            a,b=run.events[pos]
            pos+=1
            if reset:
                reset()
            if scope=="evict":
                run.scratch.fill_(pos%251)
            else:
                play()
                if reset:
                    reset()
            a.record()
            play()
            b.record()
    wall=sync_time()-start
    hw_end=telemetry()
    samples={k:[] for k in calls}
    for i,name in enumerate(n for block in sequence for n in block):
        a,b=run.events[i]
        samples[name].append(round(a.elapsed_time(b)*1000,6))
    run.write("time",phase=scope,order=sequence,samples=samples,wall_s=wall,hw_begin=hw_begin,hw=hw_end)
    assert pos==count and all(min(v)>0 and len(v)==BLOCKS for v in samples.values())
    for snapshot in hw_begin,hw_end:
        assert (snapshot["sm"],snapshot["mem"],snapshot["other"])==(1215,1215,0), snapshot


def collect(k,r,out):
    build.verify_plan()
    info=build.info(k)
    dest=out/f"{k}-{r}.jsonl.gz"
    assert not dest.exists()
    if r!=SMOKE:
        preflight=out/f"{k}-{SMOKE}.jsonl.gz"
        with gzip.open(preflight,"rt") as f:
            pre=[json.loads(row) for row in f]
        assert pre[-1]["kind"]=="done" and pre[1]["build"]==info
    code=["../transfer/"+name for name in FILES]+["../merge/driver_graph.py","../merge/locked.sh"]
    print(k,r, "preflight" if r==SMOKE else "timed",flush=True)
    with session(dest,seed(k,r),code) as run:
        device=torch.cuda.get_device_properties(0)
        assert device.name=="NVIDIA A100-SXM4-40GB" and device.multi_processor_count==108
        assert torch.cuda.get_device_capability()==(8,0)
        run.write("setup",case=k,round=r,build=info,sm_count=device.multi_processor_count,
                  preflight=None if r==SMOKE else sha(preflight))
        timer=load(k,False)
        trace=load(k,True)
        rows={}
        for t in run.order(spec(k)):
            batch=Batch(t,r)
            items=prepare(batch,run,timer,trace)
            rows[t["index"]]=(batch,items)
        print(k,r,"checked",len(rows), "cases", flush=True)
        if r!=SMOKE:
            for scope in run.order(SCOPES):
                timed(run,k,r,scope,rows)
                for batch,graphs in rows.values():
                    for a,play in graphs.items():
                        batch.reset()
                        play()
                        log_check(run,batch,a,"after_"+scope)
        print(k,r,"done",flush=True)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("case",choices=CASES)
    ap.add_argument("round",type=int,choices=(*ROUNDS,SMOKE))
    ap.add_argument("--out",type=Path,default=RESULTS/"raw")
    args=ap.parse_args()
    collect(args.case,args.round,args.out)
