"""FBGEMM forward bounds checks, grouped with interchangeable offsets and views."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.pilot.common import session,sync_time,telemetry
from .bags_build import ARMS,check,folder,symbol
from .bags_design import (DIRECTORY,MODES,PHASES,arms,blocks,lengths,phases,schedule,seed,verify)
from .bags_graphs import INFO,arrays,describe
from .bags_source import PRS,SOURCES,digest
from .build import HERE
from .design import read
from .greedy_model import capture

FILES=("BAGS.md","bags.py","bags_build.py","bags_design.py","bags_graphs.py","bags_source.py",
       "bags_suite.py","bags_sources.csv","bags_grid.csv","bags_pairs.csv","bags_graphs.csv",
       "bags_examples.csv","bags_skew.py","bags_upstream.csv","driver_graph.py","greedy_model.py","framework_check.py","warper_nodes.py",
       "aten_build.py","clean_code.py","locked.sh")


def link(p):
    ops={}
    for a in ARMS:
        torch.ops.load_library(folder(p,a)/"operator.so")
        ops[a]=getattr(torch.ops,symbol(p,a)).run
    ops["aa"]=ops["old"]
    return ops


def sha(x):
    return digest(x.detach().contiguous().cpu().numpy().tobytes())


def guarded(n,dtype):
    all_items=torch.full((n+512,),-11111,dtype=dtype,device="cuda")
    return all_items,all_items[256:-256]


def weights(e,d):
    a,b=torch.randint(-15,16,(2,e),dtype=torch.int32,device="cuda")
    j=torch.arange(d,dtype=torch.int32,device="cuda")
    x,y,c=j%7-3,j%5-2,j%13-6
    w=(a[:,None]*x+b[:,None]*y+c).float()/128
    return w,(a,b,x,y,c)


def oracle(parts,flat,off):
    # Exact dyadic sums. The integer scan has a different indexing algorithm.
    a,b,x,y,c=parts
    def sums(v):
        pref=torch.cat((off.new_zeros(1),v[flat].cumsum(0,dtype=torch.long)))
        vals=pref[off]
        return (vals[1:]-vals[:-1])[:,None]
    return (sums(a)*x+sums(b)*y+torch.diff(off)[:,None]*c).float()/128


class Group:
    def __init__(self,run,r,g):
        head=g[0]
        p,b,e,t,m=[head[k] for k in ("pr","bags","entries","tables","used")]
        tp=torch.int64 if head["bits"]==64 else torch.int32
        self.p,self.m,self.e=p,m,e
        self.g={item["index"]:item for item in g}
        self.raw={}
        self.tensors={}
        for name,n,d in (("indices",m+1,tp),("offsets",b+1,tp),("rows",t,torch.long),("warning",1,torch.long)):
            self.raw[name],self.tensors[name]=guarded(n,d)
        self.idx,self.offs,self.rows,self.warn=self.tensors.values()
        self.rows.fill_(e)
        self.views=[self.idx[:m],self.idx]
        self.addr=dict((k,v.data_ptr()) for k,v in self.tensors.items())
        assert all(v%128==0 for v in self.addr.values())
        assert self.views[0].data_ptr()==self.views[1].data_ptr()
        self.base={}
        self.expected={}
        self.inputs={}
        self.w={}
        if any(q["module"] for q in g):
            assert t==1 and tp==torch.long
            self.w={s:weights(e,int(s[6:])) for s in PHASES[2:]}
        if not head["graph"]:
            flat=torch.randint(0,e,(m+1,),dtype=tp,device="cuda")
            flat[m]=e+17
            content=sha(flat[:m])
        for q in g:
            i=q["index"]
            if q["graph"]:
                counts,ids,perm,meta=arrays(q["graph"],q["orientation"],q["policy"],r)
                assert {k:str(v) for k,v in meta.items()} in read(INFO)
                flat=torch.tensor(np.append(ids,e+17),dtype=tp,device="cuda")
                content=sha(flat[:m])
                assert content==meta["flat"]
                canonical=np.argsort(perm)
            else:
                counts=lengths(q,r)
                canonical=np.flatnonzero(counts) if q["module"] else None
            desc=describe(counts)
            assert desc["bags"]==b and desc["used"]==m
            offsets=torch.tensor(np.concatenate(([0],np.cumsum(counts))),dtype=tp,device="cuda")
            self.base[i]=(flat,offsets)
            summary={}
            if q["module"]:
                rows=torch.as_tensor(canonical,dtype=torch.long,device="cuda")
                assert desc["peak"]*81 < 2**24
                for s,(w,parts) in self.w.items():
                    value=oracle(parts,flat[:m],offsets)
                    self.expected[i,s]=value
                    summary[s]=dict(result=sha(value),canonical=sha(value[rows]),rows=len(canonical))
            self.inputs[i]=dict(**desc,flat=content,offsets=sha(offsets),outputs=summary)
        run.write("inputs",views=[dict(n=x.numel(),ptr=x.data_ptr()) for x in self.views],
                  addr=self.addr,weights={s:sha(w) for s,(w,_) in self.w.items()},items=self.inputs)
        self.graphs={}

    def restore(self,i):
        flat,off=self.base[i]
        self.idx.copy_(flat)
        self.offs.copy_(off)

    def call(self,fn,s,z):
        fn(self.rows,self.views[z],self.offs,self.warn,MODES[self.p])
        if s!="op":
            return F.embedding_bag(self.views[0],self.w[s][0],self.offs,mode="sum",include_last_offset=True)

    def intact(self,i,indices=None):
        flat,off=self.base[i]
        return (torch.equal(self.idx,flat if indices is None else indices)
                and torch.equal(self.offs,off) and bool((self.rows==self.e).all())
                and all(bool((x[:256]==-11111).all()) and bool((x[-256:]==-11111).all())
                        for x in self.raw.values()))

    def setup(self,run,ops):
        keys={}
        for i,t in self.g.items():
            for s in ("op",*phases(t)[2:]):
                for a in arms("write" if s=="op" else s):
                    keys.setdefault((s,t["padding"],a),i)
        nodes=[]
        for s,z,a in run.order(keys):
            i=keys[s,z,a]
            self.restore(i)
            play,y,k=capture(partial(self.call,ops[a],s,z))
            self.graphs[s,z,a]=(play,y)
            nodes.append(dict(scope=s,padding=z,arm=a,nodes=k))
        run.write("setup",graphs=nodes)

    def verify(self,run,stage):
        seen=[]
        for i,t in self.g.items():
            for s in ("op",*phases(t)[2:]):
                for a in arms("write" if s=="op" else s):
                    self.restore(i)
                    play,y=self.graphs[s,t["padding"],a]
                    self.warn.fill_(-99)
                    if y is not None:
                        y.fill_(float("nan"))
                    play()
                    good=y is None if s=="op" else y is not None and torch.equal(y,self.expected[i,s])
                    seen.append(dict(index=i,scope=s,arm=a,warning=int(self.warn.item()),
                                     intact=self.intact(i),exact=good))
        valid=all(k["warning"]==0 and k["intact"] and k["exact"] for k in seen)
        run.write("check",stage=stage,seen=seen,valid=valid)
        return valid

    def negative(self,run,seen):
        i=next(iter(self.g))
        pos=[0,self.m//2,self.m-1]
        assert len(set(pos))==3
        expected=self.base[i][0].clone()
        expected[pos]=0
        info=[]
        for (s,z,a),(play,_) in self.graphs.items():
            q=next(q for q in self.g.values() if q["padding"]==z)
            k=(q["bits"],a,z,q["new"] if a=="new" else "")
            if s!="op" or k in seen:
                continue
            seen.add(k)
            self.restore(i)
            self.idx[pos]=self.e+19
            self.warn.fill_(-99)
            play()
            info.append(dict(key=k,indices=pos,count=int(self.warn.item()),repaired=self.intact(i,expected)))
        run.write("negative",probes=info)
        return all(q["repaired"] and q["count"]==3 for q in info)

    def timing(self,run,r,group,g,phase):
        order=blocks(self.p,r,group,g,phase)
        links={}
        for label in order[0]:
            head,a=label.split(":")
            i=int(head)
            s="op" if phase in PHASES[:2] else phase
            links[label]=(i,self.graphs[s,self.g[i]["padding"],a][0])
        total=sum(map(len,order))
        while len(run.events)<total:
            pair=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for e in pair:
                e.record()
            run.events.append(pair)
        for _ in range(3):
            for label in run.order(links):
                i,fn=links[label]
                self.restore(i)
                fn()
        begin=sync_time()
        torch.cuda._sleep(10000000)
        step=0
        for row in order:
            for label in row:
                i,fn=links[label]
                a,b=run.events[step]
                step+=1
                self.restore(i)
                if phase=="write":
                    run.scratch.fill_(step%251)
                elif phase=="repeat":
                    fn()
                a.record()
                fn()
                b.record()
        duration=sync_time()-begin
        values={label:[] for label in links}
        for k,label in enumerate(x for row in order for x in row):
            a,b=run.events[k]
            values[label].append(round(a.elapsed_time(b)*1000,6))
        run.write("time",phase=phase,order=order,samples=values,wall_s=duration,hw=telemetry())


@torch.inference_mode()
def main(p,r,out):
    verify()
    builds,sections=check(installed=True)
    with session(out/f"{p}-{r}.jsonl.gz",seed(p,r),[str(HERE/f) for f in FILES]) as run:
        ops=link(p)
        groups=schedule(p,r)
        run.tags=dict(pr=p,run=r)
        def select(rows):
            return [x for x in rows if int(x["pr"])==p]
        run.write("config",sm=torch.cuda.get_device_properties(0).multi_processor_count,
                  order=[g[0]["group"] for g in groups],scratch=run.scratch.numel(),
                  builds=select(builds),sections=select(sections),sources=select(read(SOURCES)))
        probes=set()
        failures=[]
        for j,g in enumerate(groups):
            start=sync_time()
            idx=g[0]["group"]
            run.tags.update(pos=j,group=idx)
            print("group",j,idx,len(g),flush=True)
            run.write("open",cases=g,hw=telemetry())
            v=Group(run,r,g)
            v.setup(run,ops)
            ok=v.verify(run,"before")
            if ok:
                if r==3:
                    ok=v.negative(run,probes)
                else:
                    for phase in (PHASES if v.w else PHASES[:2]):
                        v.timing(run,r,idx,g,phase)
                ok=v.verify(run,"after") and ok
            del v
            if not ok:
                failures.append(idx)
            run.write("close",valid=ok,seconds=sync_time()-start,hw=telemetry())
            torch.cuda.empty_cache()
        run.tags=dict(pr=p,run=r)
        run.write("complete",failures=failures,hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--pr",type=int,choices=PRS,required=True)
    cli.add_argument("--run",type=int,choices=range(4),required=True)
    cli.add_argument("--out",type=Path,default=DIRECTORY)
    opt=cli.parse_args()
    main(opt.pr,opt.run,opt.out)
