"""Change the Swin score penalty in place, keeping every model graph fixed."""
from collections import Counter
from contextlib import contextmanager
import gc
from importlib.metadata import version
import torch

from experiments.pilot.common import compare,session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_design import weights
from .build import HERE,RESULTS
from .driver_graph import launches
from .framework import bind,dnn,manifest
from .framework_data import guard,result
from .framework_check import validate
from .lm_inputs import signature
from .shift import SOURCE,arguments,timing
from .shift_design import ARMS,DEPLOY,FULL,REPS,assignments,census,images,seed,sites
from .shift_observe import masks
from .site_assets import images as load_images
from .vision_ops import imagesize,pretrained
from .vtrace_call import gold,key
from .vtrace_design import config

ROOT=RESULTS/"shift_full"
FILES=SOURCE+("SHIFT_FULL.md","shift_full.py")
PAIR=(64,100)


def capture(fn):
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    y=fn()
    g.capture_end()
    g.instantiate()
    g.replay()
    return g.replay,y,launches(g)


def paths(rows,pr,stream,handle):
    state={}
    for t in rows:
        cfg=config(dict(t,op="softmax"),pr,"f16",1)
        pads=[]
        x=guard(torch.zeros((t["m"],t["n"],1),dtype=torch.float16,device="cuda"),pads).zero_()
        out,work,direct=bind(cfg,dict(x=x),dict(y=x),pads,stream,handle)
        trace={}
        for a,f in direct.items():
            f()
            _,_,trace[a]=capture(f)
        validate(cfg,trace)
        state[t["site"]]=dict(config=cfg,pads=pads,out=out,work=work,direct=direct,trace=trace)
    return state


def intact(state):
    pads=[v for z in state.values() for v in z["pads"]]
    return all(bool((torch.cat([t for t in pads if t.dtype==d])==25).all()) for d in {t.dtype for t in pads})


@contextmanager
def replace(net,rows,state,arm,verify=False):
    calls=[]
    saved=[]
    def select(t):
        slot=state[t["site"]]
        a=assignments(t,arm)
        f=slot["direct"][a]
        params=f.args[1]
        def invoke(x):
            assert x.is_contiguous() and x.dtype==torch.float16 and x.data_ptr()%16==0
            assert x.shape[-1]==t["n"] and x.numel()==t["m"]*t["n"]
            params.x=x.data_ptr()
            f()
            out=slot["out"][a]
            if verify:
                want,_=gold("softmax",dict(x=x.view(t["m"],t["n"],1)))
                quality=result(slot["config"],out,want,{})
            else:
                quality=None
            calls.append((t["site"],a,quality))
            return out["y"].view_as(x)
        return invoke
    try:
        for t in rows:
            obj=net.get_submodule(t["source"])
            assert isinstance(obj,torch.nn.Softmax) and obj.dim==-1 and "forward" not in obj.__dict__
            saved.append(obj)
            obj.forward=select(t)
        yield calls
    finally:
        for obj in saved:
            del obj.forward
    assert [(t["site"],assignments(t,arm)) for t in rows]==[(i,a) for i,a,_ in calls]


def describe(x,y):
    result=compare(x,y)
    result["top"]=bool((x.argmax(-1)==y.argmax(-1)).all())
    return result


def pack_graphs(net,rows,state,x,run):
    ys={}
    graphs={}
    common=None
    for arm in run.order(DEPLOY):
        with replace(net,rows,state,arm):
            ref=net(x)
        with replace(net,rows,state,arm):
            graphs[arm],ys[arm],nodes=capture(lambda:net(x))
        assert torch.equal(ref,ys[arm])
        actual=key(nodes)
        expected=Counter()
        for t in rows:
            expected.update(key(state[t["site"]]["trace"][assignments(t,arm)]))
        assert not expected-actual
        other=actual-expected
        if common is None:
            common=other
        assert other==common
        run.write("graph",arm=arm,nodes=len(nodes),outside=sum(other.values()),
                  signatures=sorted(actual.items()),expected=sorted(expected.items()))
    return graphs,ys


def panel(net,rows,pictures,r,pr,run,handle,stream,smoke):
    start=sync_time()
    slots=masks(net,rows)
    saved={i:v.clone() for i,v in slots.items()}
    points={p:{i:t.masked_fill(t.ne(0),-float(p)) for i,t in saved.items()} for p in PAIR}
    addresses={i:v.data_ptr() for i,v in slots.items()}

    def switch(p):
        for i,v in slots.items():
            v.copy_(points[p][i])

    state=paths(rows,pr,stream,handle)
    run.write("paths",signatures={i:a["trace"] for i,a in state.items()})
    x=pictures[0].clone()
    graphs,ys=pack_graphs(net,rows,state,x,run)
    run.write("prepared",setup=sync_time()-start)
    for j in run.order(range(1 if smoke else REPS)):
        run.tags.update(request=j)
        x.copy_(pictures[j])
        book={}
        quality={}
        for p in run.order(PAIR):
            switch(p)
            native=net(x)
            assert bool(torch.isfinite(native).all())
            a=book[p]=dict(native=native)
            checks=quality[p]={}
            for arm in run.order(graphs):
                with replace(net,rows,state,arm,verify=True) as calls:
                    a[arm]=net(x)
                ys[arm].fill_(torch.nan)
                graphs[arm]()
                assert torch.equal(a[arm],ys[arm])
                checks[arm]=dict(passed=all(t["valid"] for i,side,t in calls),
                                 probability=all(t["checks"]["y"]["distribution"] for i,side,t in calls),
                                 count=len(calls),failures=[(i,q) for i,side,q in calls if not q["valid"]])
            assert torch.equal(a["old"],a["aa"]) and intact(state)
            run.write("check",penalty=p,calls=checks,
                      reference={k:describe(v,native) for k,v in a.items() if k!="native"},
                      parent={k:describe(v,a["old"]) for k,v in a.items() if k!="native"},
                      outputs={k:signature([v]) for k,v in a.items()})
        run.write("image",image=signature([x]),same={k:describe(book[64][k],y) for k,y in book[100].items()})
        if not smoke:
            timing(run,graphs,PAIR,switch,21,"full",None)
        for p in run.order(PAIR):
            switch(p)
            for arm in run.order(graphs):
                ys[arm].fill_(torch.nan)
                graphs[arm]()
                assert torch.equal(ys[arm],book[p][arm])
        assert torch.equal(x,pictures[j]) and intact(state)
        assert addresses=={i:t.data_ptr() for i,t in masks(net,rows).items()}
        run.write("after",stable=True,guards=True)
        run.tags.pop("request")
    switch(100)
    assert all(torch.equal(t,saved[i]) for i,t in slots.items())
    run.write("end",peak=torch.cuda.max_memory_allocated(),elapsed=sync_time()-start,hw=telemetry())
    print(run.tags,"seconds",round(sync_time()-start,2),flush=True)


@torch.no_grad()
def main(model,r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    path=out/f"{model}-{r}.jsonl.gz"
    net=pretrained(model)
    ids=images(r,True)
    cfg,imageset=load_images(net,[[k] for k in ids],imagesize(model))
    with session(path,seed(model,r,True),[str(HERE/t) for t in FILES]) as run:
        net=net.half().cuda().eval()
        rows=sites(model)
        assert census(model,net)==rows
        stream=torch.cuda.current_stream().cuda_stream
        pictures=[x.to(device="cuda",dtype=torch.float16) for x in imageset]
        with dnn(stream) as (handle,v):
            run.write("model",model=model,run=r,smoke=smoke,cudnn=v,corpus=CORPUS_HASH,
                      ids=ids,timm=version("timm"),config=cfg,weights=weights(model),libraries=manifest())
            for pr in run.order(FULL):
                run.tags=dict(model=model,pr=pr,run=r)
                panel(net,rows,pictures,r,pr,run,handle,stream,smoke)
                gc.collect()
                torch.cuda.empty_cache()
        run.tags={}
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    a=arguments(ROOT)
    main(a.model,a.run,a.smoke,a.out)
