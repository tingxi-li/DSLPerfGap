"""Prepare matched historical binaries for one observed or substituted activation."""
from collections import Counter
import json
import torch
from experiments.pilot.common import sync_time
from .driver_graph import launches
from .framework import LaunchError,bind
from .framework_data import EPS,guard,result
from .framework_design import BASE
from .graph_nodes import runtime
from .lm_inputs import signature


def stamp(feed):
    return dict(x=signature([feed["x"]]),
                parameters=signature([feed[k] for k in sorted(feed) if k!="x"]))


def substitute(feed,seed):
    x=feed["x"]
    rng=torch.Generator(device=x.device).manual_seed(seed)
    data=torch.randint(-128,129,x.shape,generator=rng,device=x.device,dtype=torch.int32)
    return dict(feed,x=(data/64).to(x.dtype))


def gold(op,feed):
    x=feed["x"]
    if op=="softmax":
        return dict(y=torch.softmax(x,dim=1,dtype=torch.float64).to(x.dtype)),{}
    assert op=="layer"
    m,n,_=x.shape
    data=x.reshape(m,n).double()
    var,mu=torch.var_mean(data,dim=1,correction=0)
    inv=torch.rsqrt(var+EPS)
    normalized=(data-mu[:,None])*inv[:,None]
    output=normalized*feed["scale"].double()+feed["bias"].double()
    return dict(y=output.view(m,n,1).to(x.dtype),a=mu.float(),b=var.float()),dict(rstd=inv.float())


def target(c,outputs,extra):
    if c["op"]=="softmax":
        return outputs,{}
    if c["pr"]<20000:
        return dict(outputs,b=extra["rstd"]),{}
    return outputs,(extra if c["pr"] in (76890,77337,78321) else {})


def key(nodes):
    return Counter(json.dumps(q,sort_keys=True) for q in nodes)


class Trial:
    def __init__(self,c,record,handle,stream):
        original,want,aux=record
        self.c=c
        self.original=original
        self.gold,self.aux=target(c,want,aux)
        self.pads=[]
        self.inputs={k:guard(t,self.pads).copy_(t) for k,t in original.items()}
        assert all(v.data_ptr()%256==0 for v in self.inputs.values())
        self.outputs,self.work,self.direct=bind(c,self.inputs,self.gold,self.pads,stream,handle)
        self.warm={}
        self.nodes={}
        self.answers={}
        self.poison()

    def poison(self):
        for out in self.outputs.values():
            for t in out.values():
                t.fill_(torch.nan)

    def integrity(self):
        guards=all(bool((torch.cat([q for q in self.pads if q.dtype==k])==25).all())
                   for k in {q.dtype for q in self.pads})
        intact=all(torch.equal(v,self.original[k]) for k,v in self.inputs.items())
        return dict(guards=guards,intact=intact)

    def valid(self):
        ok=self.integrity()
        ok["exact"]=all(torch.equal(t,self.answers[a][k]) for a,d in self.outputs.items() for k,t in d.items())
        return ok

    def start(self,run):
        attempts={}
        for a in run.order(BASE):
            try:
                self.direct[a]()
                attempts[a]=0
            except LaunchError as e:
                if e.code not in (-900,1,9,701):
                    raise
                assert runtime().cudaGetLastError() in (0,e.code)
                torch.cuda.synchronize()
                attempts[a]=e.code
        sync_time()
        flags=self.integrity()
        same=not any(attempts[a] for a in ("old","aa")) and all(
            torch.equal(v,self.outputs["aa"][k]) for k,v in self.outputs["old"].items())
        quality={a:result(self.c,d,self.gold,self.aux) for a,d in self.outputs.items() if not attempts[a]}
        status="ready"
        if not all(flags.values()):
            status="corruption"
        elif any(attempts.values()):
            status="unsupported" if -900 in attempts.values() else "launch"
        elif not all(t["valid"] for t in quality.values()):
            status="numeric"
        elif not same:
            status="duplicate"
        report=dict(status=status,attempts=attempts,quality=quality,same=same,**flags)
        if status!="ready":
            return report
        self.answers={a:{k:t.clone() for k,t in d.items()} for a,d in self.outputs.items()}
        self.poison()
        for a in run.order(BASE):
            g=torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            self.direct[a]()
            g.capture_end()
            g.instantiate()
            self.nodes[a]=launches(g)
            self.warm[a]=g.replay
            g.replay()
        assert key(self.nodes["old"])==key(self.nodes["aa"])
        report.update(nodes=self.nodes,graph=self.valid())
        if not all(report["graph"].values()):
            report["status"]="replay"
        return report
