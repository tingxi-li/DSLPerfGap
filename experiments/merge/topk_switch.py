"""Invoke historical merged TopK specializations with the identical CUDA arguments."""
from argparse import ArgumentParser
import ctypes as C
from functools import partial
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .burst import capture
from .driver_graph import ParametersV2,checked,driver
from .framework import bind,dnn,manifest
from .framework_data import guard
from .shift import timing
from .tail_order import SOURCE,buffers
from .tail_order_design import digest
from .topk_switch_design import (PT,ARMS,HISTORY,ORDERS,PREP,REPLICAS,SPECIAL,check_paths,
                                 plan,schedule,seed,settings,valid_node)

ROOT=RESULTS/"topk_switch"
FILES=SOURCE+("TOPK_SWITCH.md","topk_switch.py","topk_switch_design.py","shift.py","tail_order_protocol.sha256")


def function(node):
    if node.func:
        return node.func
    resolved=C.c_void_p()
    assert node.kern
    lib=driver()
    lib.cuKernelGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
    checked(lib.cuKernelGetFunction,C.byref(resolved),node.kern)
    assert resolved.value
    return resolved.value


def params(replay):
    # The retained parent graph owns the raw arguments for its entire lifetime.
    d=driver()
    g=replay.__self__
    count=C.c_size_t(1)
    node=C.c_void_p()
    checked(d.cuGraphGetNodes,g.raw_cuda_graph(),C.byref(node),C.byref(count))
    assert count.value==1 and node.value
    result=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,node,C.byref(result))
    assert result.args and not result.extra
    assert tuple(result.grid)==(1,1,1) and result.shared==0
    return result


def actual(p):
    """Read parameter values only for a checked KeMatrixTopK<float> signature."""
    kinds=(C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.c_bool)
    slots=C.cast(p.args,C.POINTER(C.c_void_p))
    return tuple(t.from_address(slots[i]).value for i,t in enumerate(kinds))


def send(fn,b,stream,raw):
    d=driver()
    checked(d.cuLaunchKernel,fn,1,1,1,b,1,1,0,stream,raw,None)


def obtain(run,r,stream,handle):
    d=driver()
    d.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p]*3
    donors={}
    nodes={}
    bank={}
    for name,(n,k) in REPLICAS.items():
        c,=[t for t in settings() if (t["n"],t["k"])==(n,k)]
        expected,x,_=buffers(c,r+40)
        guards=[]
        out,work,direct=bind(c,dict(x=x["rise"]),expected,guards,stream,handle)
        call=direct["new"]
        call()
        replay,nodes[name]=capture(call,1)
        valid_node(nodes[name],*SPECIAL[name])
        replay()
        assert all(torch.equal(out["new"][a],val) for a,val in expected.items())
        assert all(bool((g==25).all()) for g in guards)
        info=params(replay)
        bank[name]=function(info)
        donors[name]=(direct,guards,x,out,work,replay)
    assert len(set(bank.values()))==len(SPECIAL)==6
    run.write("donors",nodes=nodes,unique=True)
    return bank,donors


def trial(run,r,c,bank,stream,handle,smoke):
    start=sync_time()
    expected,xs,hashes=buffers(c,r+40)
    run.write("case",params=c,hashes=hashes)
    guards=[]
    x=guard(xs["rise"],guards).copy_(xs["rise"])
    out,work,launch=bind(c,dict(x=x),expected,guards,stream,handle)
    streams={}
    nodes={}
    for a in run.order(HISTORY):
        launch[a]()
        streams[a],nodes[a]=capture(launch[a],1)
    valid_node(nodes["new"],*SPECIAL[plan(c)["chosen"]])
    raw=params(streams["new"])
    assert bank[plan(c)["chosen"]]==function(raw)
    dst=out["new"]
    n,k=c["n"],c["k"]
    args=(dst["y"].data_ptr(),k,dst["a"].data_ptr(),x.data_ptr(),n,n,k,1,1,True)
    assert actual(raw)==args
    for a in run.order(SPECIAL):
        b,s=SPECIAL[a]
        launch[a]=partial(send,bank[a],b,stream,raw.args)
        launch[a]()
        streams[a],nodes[a]=capture(launch[a],1)
        valid_node(nodes[a],b,s)
        memo=params(streams[a])
        assert actual(memo)==args and function(memo)==bank[a]
        out[a]=dst
    check_paths(c,nodes)
    run.write("setup",nodes=nodes,identical_arguments=True,matched=True,elapsed=sync_time()-start)

    def put(name):
        x.copy_(xs[name])

    def verify(what,fns):
        versions={}
        for value in run.order(ORDERS):
            put(value)
            record=versions[value]={}
            for a in run.order(ARMS):
                for v in out[a].values():
                    v.fill_(-32)
                fns[a]()
                record[a]=dict(intact=torch.equal(x,xs[value]),
                               matches={j:torch.equal(t,out[a][j]) for j,t in expected.items()})
        intact=all(bool((g==25).all()) for g in guards)
        valid=intact and all(t["intact"] and all(t["matches"].values())
                            for q in versions.values() for t in q.values())
        run.write("check",stage=what,safe=intact,versions=versions,valid=valid)
        return valid

    good=verify("direct",launch)
    good=verify("captured",streams) and good
    if good and not smoke:
        for mode in run.order(PREP):
            timing(run,streams,ORDERS,put,31,mode,PREP[mode])
            good=verify(mode,streams) and good
    assert all(digest(v.cpu().numpy())==hashes["x"][a] for a,v in xs.items())
    run.write("finish",valid=good,elapsed=sync_time()-start)
    return good


@torch.inference_mode()
def main(r,smoke,out):
    if smoke:
        assert out.resolve()!=ROOT.resolve()
        r=3
    builds=manifest()
    jobs=schedule(r)
    errors=[]
    with session(out/f"{PT}-{r}.jsonl.gz",seed(r),[str(HERE/t) for t in FILES]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        with dnn(stream) as (handle,version):
            run.write("panel",pr=PT,run=r,smoke=smoke,builds=builds,cudnn=version)
            bank,keepalive=obtain(run,r,stream,handle)
            for i,t in enumerate(jobs):
                run.tags=dict(pr=PT,run=r,pos=i,index=t["index"])
                print(PT,r,i,t["n"],t["k"],flush=True)
                if not trial(run,r,t,bank,stream,handle,smoke):
                    errors.append(t["index"])
            assert len(keepalive)==6
        run.tags={}
        run.write("complete",hw=telemetry(),count=len(jobs),failures=errors)
        print("complete",r,len(jobs),errors,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.run,a.smoke,a.out)
