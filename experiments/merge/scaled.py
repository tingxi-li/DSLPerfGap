"""Replay the same CCCL bit-window tests with a published benchmark length."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .cub_build import digest
from .radix import (PR, FILES as INPUTS, capture_cases, expected_numpy, benchmark, tensors, target,
                    agrees, inspect_graph, windows)
from .scaled_build import COUNT,exe,MANIFEST
from .scaled_design import design,ends,draws,RNG

FILES=INPUTS+("SCALED.md","scaled_build.py","scaled_design.py","scaled.py","scaled_grid.csv")
MANIFESTS=("radix_ci_builds.csv","radix_builds.csv",MANIFEST)


def parse_payload(raw,k):
    pos,values=0,{}
    while pos<len(raw):
        bits,n,a,z,d,offset=struct.unpack_from("<6q",raw,pos)
        pos+=48
        assert bits==k and n==COUNT and d in (0,1) and offset in (0,1)
        size=n*(k//8)
        x,y=raw[pos:pos+size],raw[pos+size:pos+2*size]
        pos+=2*size
        assert len(x)==len(y)==size
        key=a,z,bool(d)
        assert key not in values
        cases=dict(k=k,v=0,o=64,n=n,first=a,last=z,descending=bool(d),offset=offset,
                   entropy="C2H",input_hash=sha256(x).hexdigest(),output_hash=sha256(y).hexdigest())
        values[key]=(cases,x,y)
    assert set(values)==set(windows(k))
    return values


def enlarged(arm,k,seed):
    program=exe(arm,k)
    start=perf_counter()
    with TemporaryDirectory() as temp:
        env=dict(os.environ)
        env.pop("C2H_SEED_COUNT_OVERRIDE",None)
        proc=subprocess.run([program,"--rng-seed",str(seed),"--order","decl","--colour-mode","none"],
                            cwd=temp,env=env,text=True,capture_output=True)
        print(program.name,k,proc.returncode,proc.stdout[-420:],proc.stderr[-420:],flush=True)
        proc.check_returncode()
        counts=re.search(r"All tests passed\s*\((\d+) assertions? in (\d+) test cases?\)",proc.stdout)
        if not counts:
            raise ValueError(proc.stdout[-400:])
        raw=Path(temp,"capture.bin").read_bytes()
    return parse_payload(raw,k),dict(version=arm,k=k,rng=seed,assertions=int(counts[1]),
                      tests=int(counts[2]),payload=sha256(raw).hexdigest(),binary=digest(program),
                      elapsed=perf_counter()-start)


def prefix(original,large):
    info,u,_=original
    big,x,_=large
    k=info["k"]
    n=info["n"]
    assert n<big["n"] and len(u)==n*k//8
    assert all(info[c]==big[c] for c in ("k","v","o","first","last","descending"))
    copy=x[:len(u)]
    y,_=expected_numpy(np.frombuffer(copy,dtype="int"+str(k)),k,info["first"],info["last"],info["descending"])
    v=y.tobytes()
    return dict(big,n=n,input_hash=sha256(copy).hexdigest(),output_hash=sha256(v).hexdigest()),copy,v


def inputs(trial):
    runs=[]
    captured={}
    for k in (8,16):
        for source,fn in (("original",capture_cases),("million",enlarged)):
            for arm in (("old","new") if trial!=1 else ("new","old")):
                cases,stats=fn(arm,k,RNG[trial])
                if (source,k) in captured:
                    assert captured[source,k]==cases and runs[-1]["payload"]==stats["payload"]
                captured[source,k]=cases
                runs.append(dict(source=source,**stats))
        captured["prefix",k]={key:prefix(captured["original",k][key],captured["million",k][key])
                              for key in windows(k)}
    observed={}
    for j,row in enumerate(design("tests")):
        k=row["k"]
        key=row["first"],row["last"],row["descending"]
        example=captured[row["source"],k][key]
        observed[j]=example
        assert all(example[0][t]==r for t,r in row.items() if t!="source")
    return runs,observed


def same_output(run,spec,u):
    n,k,v,b=map(spec.get,("n","k","v","last"))
    start=sync_time()
    assert u.dtype==np.int32 and len(u)==n and u.min()>=0 and u.max()<2**b
    src=u.astype("int"+str(k),copy=False)
    ix=np.argsort(u,kind="stable")
    x=torch.from_numpy(src).cuda()
    val=torch.arange(n,dtype=torch.int32,device="cuda") if v else None
    gold=torch.from_numpy(src[ix]).cuda(),torch.from_numpy(ix.astype(np.int32)).cuda() if v else None
    saved=x.clone(),val.clone() if v else None
    outputs,ops,workspace={},{},{}
    for end in ends(b,k):
        for arm in PR:
            name=f"{arm}_{end}"
            y=torch.empty_like(x),torch.empty_like(val) if v else None
            outputs[name]=y
            ops[name],workspace[name]=target(x,val,*y,dict(spec,last=end),arm,False,False)
    store=torch.empty(max(workspace.values()),dtype=torch.uint8,device="cuda")
    direct={a:partial(fn,store.data_ptr()) for a,fn in ops.items()}
    direct["aa"]=direct[f"old_{b}"]

    def check(phase):
        correct={a:agrees(y,gold) for a,y in outputs.items()}
        intact=agrees((x,val),saved)
        ok=all(correct.values()) and intact
        run.write("check",phase=phase,correct=correct,intact=intact,valid=ok)
        return ok

    for a in run.order(direct):
        direct[a]()
    if not check("initial"):
        run.write("invalid",failure="initial")
        return False
    meta,replays={},{}
    sync_time()
    for name in run.order(direct):
        graph=torch.cuda.CUDAGraph(keep_graph=True)
        graph.capture_begin()
        direct[name]()
        graph.capture_end()
        graph.instantiate()
        meta[name]=inspect_graph(graph)
        assert meta[name]
        replays[name]=graph.replay
        graph.replay()
    if not check("captured"):
        run.write("invalid",failure="capture")
        return False
    run.write("setup",required=workspace,nodes=meta,elapsed=sync_time()-start)
    jobs=dict(direct=direct,graph=replays)
    ok=True
    for phase in run.order(jobs):
        run.bench(jobs[phase],phase,prep="evict",blocks=31)
        ok=check(phase) and ok
    if not ok:
        run.write("invalid",failure="after")
    return ok


@torch.inference_mode()
def main(args):
    test=args.panel=="tests"
    cases,pool=inputs(args.run) if test else ([],{})
    path=args.out/f"{args.panel}-{args.run}.jsonl.gz"
    seed=1710007+args.run*1111+int(test)
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        run.tags=dict(panel=args.panel,run=args.run)
        run.write("change",smoke=args.smoke,revisions=PR,cases=cases,
                  builds={f:digest(RESULTS/f) for f in MANIFESTS})
        values={b:draws(args.run,b) for b in (5,8)}
        for j,d in run.order(list(enumerate(design(args.panel)))):
            if args.smoke and (test and j%36 not in (2,20) or not test and j not in (4,19,29,34)):
                continue
            base=dict(index=j,run=args.run,suite=args.panel)
            if test:
                c=pool[j]
                run.tags=dict(base,panel="functional",source=d["source"],**c[0])
                x,v=tensors(c[0],c)
                ok=benchmark(run,c[0],x,v,c)
            else:
                u=values[d["last"]][:d["n"]]
                run.tags=dict(base,panel="bounded",**d,input_hash=sha256(u.tobytes()).hexdigest())
                ok=same_output(run,d,u)
            print(args.panel,j,d["source"],d["k"],d["last"],ok,flush=True)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--panel",choices=("tests","bounded"),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"scaled")
    main(p.parse_args())
