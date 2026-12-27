"""FBGEMM #6998 operator replay and single-call completion with integer and FP32 controls."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .bags import guarded,sha
from .bags_design import lengths,verify as bags
from .bags_graphs import INFO,arrays,describe
from .build import HERE
from .design import read
from .greedy_model import capture
from .segments_build import ARMS,check,folder,name
from .segments_design import (PHASES,ROOT,arms,order,phases,schedule,seed,sizes,verify)
from .segments_source import ORIGIN,PR,ROWS,BATCH

FILES=("SEGMENTS.md","segments.py","segments_suite.py","segments_source.py","segments_build.py",
       "segments_design.py","segments_grid.csv","segments_pairs.csv","segments_sources.csv",
       "bags.py","bags_source.py","bags_design.py","bags_build.py","bags_graphs.py","bags_graphs.csv",
       "bags_grid.csv","bags_examples.csv","bags_pairs.csv","aten_build.py","clean_code.py","greedy_model.py",
       "driver_graph.py","locked.sh")
VALUE={"i32":torch.int32,"i64":torch.int64,"f32":torch.float32}


def ops():
    fn={}
    for arm in ARMS:
        torch.ops.load_library(folder(arm)/"operator.so")
        fn[arm]=getattr(torch.ops,name(arm)).run
    fn["aa"]=fn["old"]
    return fn


def author():
    # Preserve the order of the two draws made by the upstream correctness test.
    gen=torch.Generator(device="cpu").manual_seed(0)
    return {s:torch.randint(-1000,1000,(BATCH*sum(ROWS),),dtype=VALUE[s],generator=gen)
            for s in ("i32","i64")}


def generate(t,r,frame):
    u=t["origin"]
    if u<0:
        return sizes(t),None,None,None
    q=frame[u]
    if q["graph"]:
        a,b,c,x=arrays(q["graph"],q["orientation"],q["policy"],r)
        assert {k:str(v) for k,v in x.items()} in read(INFO)
        return a,b,np.argsort(c),x["flat"]
    return lengths(q,r),None,None,None


def oracle(flat,off,batch):
    ptr=off.long()*batch
    prefix=torch.cat((ptr.new_zeros((1,)),flat.cumsum(0,dtype=torch.long)))
    return torch.diff(prefix[ptr]).to(flat.dtype)


def intact(all_items):
    return bool((all_items[:256]==-11111).all() and (all_items[-256:]==-11111).all())


def key(t,a):
    return t["segments"],t["values"],a


class Panel:
    def __init__(self,run,g,r,frame,dev):
        self.items={t["index"]:t for t in g}
        self.base={}
        self.target={}
        self.direct={}
        self.graph={}
        t=g[0]
        family=t["family"]
        tp=VALUE[t["dtype"]]
        indexes=torch.int32 if t["bits"]==32 else torch.int64
        m=max(v["segments"] for v in g)
        n=max(v["values"] for v in g)
        self.all_vals,self.vals=guarded(n,tp)
        self.all_ptr,self.ptr=guarded(m+1,indexes)
        if family=="test":
            self.flat=dev[t["dtype"]].to("cuda")
        elif family!="lists":
            self.flat=torch.randint(-8,9,(n,),device="cuda",dtype=torch.int32).to(tp)
        records={}
        for q in g:
            i=q["index"]
            sizes,neigh,perm,source=generate(q,r,frame)
            if neigh is not None:
                vals=((neigh*(2*r+1)+r)%17)-8
                self.flat=torch.tensor(vals,device="cuda",dtype=tp)
            off=np.concatenate(([0],np.cumsum(sizes)))
            info=describe(sizes)
            assert info["bags"]==q["segments"] and info["used"]*q["batch"]==q["values"]
            maximum=1000 if family=="test" else 8
            bound=maximum*q["batch"]*info["peak"]
            assert bound < (2**24 if tp==torch.float32 else 2**31)
            csr=torch.tensor(off,device="cuda",dtype=indexes)
            vals=self.flat[:q["values"]]
            result=oracle(vals,csr,q["batch"])
            canonical=np.flatnonzero(sizes) if perm is None else perm
            keep=result[torch.as_tensor(canonical,dtype=torch.long,device="cuda")]
            # Also retain complete source storage, so a short view cannot hide a write.
            padded=self.ptr.new_full((m+1,),off[-1].item())
            padded[:len(csr)].copy_(csr)
            self.base[i]=self.flat,padded
            self.target[i]=result
            records[i]=dict(**info,source=source,offsets=sha(csr),data=sha(vals),result=sha(result),bound=int(bound),
                            canonical=sha(keep),retained=len(canonical))
        assert self.ptr.data_ptr()%128==self.vals.data_ptr()%128==0
        run.write("inputs",items=records,capacity=[m+1,n],addresses=[self.ptr.data_ptr(),self.vals.data_ptr()])

    def reset(self,i):
        values,ptr=self.base[i]
        self.vals.copy_(values)
        self.ptr.copy_(ptr)

    def setup(self,run,fn):
        jobs={}
        for i,t in self.items.items():
            for a in arms(t,"write"):
                jobs.setdefault(key(t,a),i)
        summary=[]
        for m,n,a in run.order(jobs):
            i=jobs[m,n,a]
            t=self.items[i]
            self.reset(i)
            call=partial(fn[a],t["batch"],self.ptr[:m+1],self.vals[:n])
            self.direct[m,n,a]=call
            play,out,trace=capture(call)
            self.graph[m,n,a]=play,out
            summary.append(dict(segments=m,values=n,arm=a,trace=trace))
        run.write("setup",graphs=summary)

    def verify(self,run,stage):
        checks=[]
        for i,t in self.items.items():
            for mode in (("graph","sync") if t["sync"] else ("graph",)):
                for a in arms(t,mode):
                    self.reset(i)
                    k=key(t,a)
                    if mode=="graph":
                        play,y=self.graph[k]
                        y.fill_(-123456789)
                        play()
                    else:
                        y=self.direct[k]()
                    expected=self.target[i]
                    assert y.dtype==expected.dtype and y.shape==expected.shape
                    vals,ptr=self.base[i]
                    checks.append(dict(index=i,mode=mode,arm=a,exact=torch.equal(y,expected),
                                       untouched=torch.equal(self.vals,vals) and torch.equal(self.ptr,ptr),
                                       guards=intact(self.all_vals) and intact(self.all_ptr)))
        valid=all(v["exact"] and v["untouched"] and v["guards"] for v in checks)
        run.write("check",stage=stage,checks=checks,valid=valid)
        return valid

    def time(self,run,r,g,phase):
        orderings=order(g,r,phase)
        calls={}
        host=phase=="sync"
        for label in orderings[0]:
            tag,a=label.split(":")
            i=int(tag)
            k=key(self.items[i],a)
            calls[label]=(i,self.direct[k] if host else self.graph[k][0])
        ns=len(calls)*len(orderings)
        if not host:
            while len(run.events)<ns:
                pair=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                for z in pair:
                    z.record()
                run.events.append(pair)
        for _ in range(3):
            for label in run.order(calls):
                i,fn=calls[label]
                self.reset(i)
                fn()
        times={k:[] for k in calls}
        start=sync_time()
        if not host:
            torch.cuda._sleep(10000000)
        j=0
        for row in orderings:
            for tag in row:
                i,fn=calls[tag]
                self.reset(i)
                if host:
                    torch.cuda.synchronize()
                    t0=perf_counter_ns()
                    result=fn()
                    torch.cuda.synchronize()
                    duration=perf_counter_ns()-t0
                    times[tag].append(duration/1000)
                    del result
                else:
                    a,b=run.events[j]
                    if phase=="write":
                        run.scratch.fill_(j%251+1)
                    else:
                        fn()
                    a.record()
                    fn()
                    b.record()
                j+=1
        elapsed=sync_time()-start
        if not host:
            for j,label in enumerate(u for sub in orderings for u in sub):
                a,b=run.events[j]
                times[label].append(round(a.elapsed_time(b)*1000,6))
        run.write("time",phase=phase,samples=times,order=orderings,wall_s=elapsed,hw=telemetry())


@torch.inference_mode()
def main(r,out):
    builds,sections=check(installed=True)
    verify()
    menu=schedule(r)
    frame=bags()[0]
    with session(out/f"{PR}-{r}.jsonl.gz",seed(r),[str(HERE/f) for f in FILES]) as run:
        fn=ops()
        dev=author()
        fail=[]
        run.tags=dict(pr=PR,run=r)
        run.write("config",sources=read(ORIGIN),builds=builds,sections=sections,scratch=run.scratch.numel(),
                  order=[g[0]["group"] for g in menu])
        for j,g in enumerate(menu):
            k=g[0]["group"]
            run.tags.update(pos=j,group=k)
            print("group",j,k,len(g),flush=True)
            start=sync_time()
            run.write("open",cases=g,hw=telemetry())
            v=Panel(run,g,r,frame,dev)
            v.setup(run,fn)
            ok=v.verify(run,"before")
            if ok:
                if r!=3:
                    for s in PHASES if any(q["sync"] for q in g) else PHASES[:2]:
                        v.time(run,r,g,s)
                ok=v.verify(run,"after")
            if not ok:
                fail.append(k)
            del v
            run.write("close",valid=ok,seconds=sync_time()-start,hw=telemetry())
            torch.cuda.empty_cache()
        run.tags=dict(pr=PR,run=r)
        run.write("complete",failures=fail,hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(4),required=True)
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.run,a.out)
