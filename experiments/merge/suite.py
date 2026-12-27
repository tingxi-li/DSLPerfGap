"""N. Paired performance measurement at the historical launcher on observed CI cases."""
from argparse import ArgumentParser
import ctypes as ct
from functools import partial
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time
from .build import HERE,RESULTS
from .ggml import launches
from .ggml_build import digest
from .suite_build import manifest,library
from .suite_design import ARMS,PHASES,PLANS,TOP,RMS,draw,sequence,seed,check
from .topk import handlers,binaries

FILES=("SUITE.md","SUITE_CI.md","suite.py","suite_design.py","suite_grid.csv","suite_build.py","suite_rms.cu",
       "suite_evidence.py","suite_inputs.csv","ggml.py","ggml_build.py","ggml_call.cu","ggml_design.py",
       "ggml_frame.py","topk.py","topk_design.py","topk_wide.py","topk_build.py","graph_nodes.py","locked.sh")
SIZE=128


def load(p):
    if p==TOP:
        records=binaries()
        return {a:records[a] for a in ("old","new")},handlers()
    records=manifest()
    fn={}
    for side,item in records.items():
        assert digest(library(side).read_bytes())==item["wrapper"]
        call=ct.CDLL(str(library(side)),mode=ct.RTLD_LOCAL).merge_ggml_call
        call.argtypes=[ct.c_void_p]*3+[ct.c_int]*5+[ct.c_float]
        call.restype=None
        fn[side]=call
    return records,dict(fn,aa=fn["old"])


def topk(q,g,device):
    n,r,k=q["n"],q["rows"],q["k"]
    def shuffle():
        return torch.rand((r,n),dtype=torch.float64,device=device,generator=g).argsort(1)
    x=shuffle().float()
    if q["ties"]:
        x.floor_divide_(max(1,min(10,k//2)))
    if q["inf"]:
        x.neg_().sub_(1)
        x[:,::3]=-torch.inf
        x[:,:k//2]=torch.inf
        x=x.gather(1,shuffle())
    values,indices=x.topk(k,dim=1)
    return x,values,indices.to(torch.int32)


def rms(q,g,device):
    shape=tuple(q[t] for t in ("z","y","m","n"))
    x=torch.empty(shape,device=device,dtype=torch.float32).uniform_(-1,1,generator=g).to(torch.bfloat16)
    view=x[tuple(slice(0,u//2) for u in x.shape)] if q["view"] else x
    assert view.shape[-1]==q["width"] and view.numel()==q["size"]
    z=view.double()
    ref=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+q["eps"])
    return x,ref,None


def inputs(q,r,device="cuda"):
    s=draw(q,r)
    g=torch.Generator(device=device).manual_seed(s)
    x,ref,ids=(topk if q["pr"]==TOP else rms)(q,g,device)
    raw=x.view(torch.uint8).cpu().numpy().tobytes()
    return x,ref,ids,dict(draw=s,digest=digest(raw),bytes=len(raw),shape=list(x.shape),target=list(ref.shape))


def topcheck(x,y,ref,ids):
    correct_range=(y>=0)&(y<x.shape[-1])
    safe=y.long().clamp_(0,x.shape[-1]-1)
    ordered=safe.sort(1).values
    unique=not torch.any(ordered[:,1:]==ordered[:,:-1]).item()
    values=x.gather(1,safe).sort(dim=1,descending=True).values
    bad=(values!=ref).sum().item()
    valid=bool(correct_range.all().item() and unique and bad==0)
    return dict(valid=valid,bad=bad,range=bool(correct_range.all().item()),unique=unique,
                same_indices=torch.equal(ordered,ids.long().sort(1).values),ordered=torch.equal(y,ids))


def rmscheck(y,ref,old):
    scaled=(y.double()-ref).abs()/(1+ref.abs())
    prior=(y.float()-old.float()).abs()/(1+old.float().abs())
    bad=int((~((scaled<=.008)&(prior<=.008))).sum().item())
    peak=scaled.max()
    return dict(valid=not bad,bad=bad,scaled=peak.item() if peak.isfinite() else None,
                exact=torch.equal(y,ref.bfloat16()),old=torch.equal(y,old))


def buffers(q,x,ref):
    ty=torch.int32 if q["pr"]==TOP else torch.bfloat16
    y,pad={},{}
    for a in ARMS:
        region=torch.full((ref.numel()+2*SIZE,),-17,dtype=ty,device=x.device)
        out=region[SIZE:-SIZE].view_as(ref)
        y[a]=out
        pad[a]=region[:SIZE],region[-SIZE:]
        if q["inplace"]:
            assert x.shape==out.shape
            out.copy_(x)
    return y,pad


class Fresh(dict):
    """bench() obtains each callable before cache eviction and start.record()."""
    def __init__(self,calls,q,x,y):
        super().__init__(calls)
        self.reset=0
        self.inplace=q["inplace"]
        self.x=x
        self.y=y

    def __getitem__(self,k):
        if self.inplace:
            self.y[k].copy_(self.x)
            self.reset+=1
        return super().__getitem__(k)


def measure(run,q,r,ops,smoke):
    t0=sync_time()
    x,ref,ids,description=inputs(q,r)
    saved=x.clone()
    y,pad=buffers(q,x,ref)
    stream=torch.cuda.current_stream().cuda_stream
    dims=[q[k] for k in ("n","m","y","z")]
    if q["pr"]==TOP:
        calls={a:partial(ops[a],stream,x.data_ptr(),None,y[a].data_ptr(),*dims,1,q["k"]) for a in ARMS}
    else:
        calls={a:partial(ops[a],stream,(y[a] if q["inplace"] else x).data_ptr(),y[a].data_ptr(),
                         *dims,q["view"],q["eps"]) for a in ARMS}
    direct=Fresh(calls,q,x,y)
    baseline={}
    def test(stage,jobs=None):
        if jobs is not None:
            for a in run.order(ARMS):
                y[a].fill_(-1 if q["pr"]==TOP else torch.nan)
                jobs[a]()
        if stage=="initial":
            baseline.update({a:z.clone() for a,z in y.items()})
        intact=torch.equal(x,saved)
        guards=all((part==-17).all().item() for arm in pad.values() for part in arm)
        outcomes={}
        for a,z in y.items():
            values=topcheck(x,z,ref,ids) if q["pr"]==TOP else rmscheck(z,ref,y["old"])
            values.update(reproduce=torch.equal(baseline[a],z),identical=torch.equal(z,y["old"]))
            # With ties any matching set of values is correct. Even
            # without ties the project's interface leaves the order free.
            if q["pr"]==RMS:
                values["valid"]&=values["reproduce"]
            outcomes[a]=values
        valid=intact and guards and all(v["valid"] for v in outcomes.values())
        run.write("validation",stage=stage,intact=intact,guards=guards,checks=outcomes,valid=valid)
        return valid
    run.write("input",**description)
    if not test("initial",direct):
        run.write("finish",valid=False,elapsed=sync_time()-t0)
        return False
    graphs,nodes={},{}
    for a in run.order(ARMS):
        # This lookup does the in-place reset outside capture.
        fn=direct[a]
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        fn()
        g.capture_end()
        g.instantiate()
        nodes[a]=launches(g)
        graphs[a]=g.replay
    replays=Fresh(graphs,q,x,y)
    if not test("replay",replays):
        run.write("finish",valid=False,elapsed=sync_time()-t0)
        return False
    modes=dict(direct=direct,graph=replays)
    phases=run.order(PHASES)
    run.write("setup",elapsed=sync_time()-t0,phases=phases,nodes=nodes)
    valid=True
    if not smoke:
        for phase in phases:
            for a in ARMS:
                y[a].fill_(-1 if q["pr"]==TOP else torch.nan)
            jobs=modes[phase]
            initial=jobs.reset
            run.bench(jobs,phase,blocks=31,prep="evict")
            assert jobs.reset-initial==q["inplace"]*(31+3)*len(ARMS)
            valid=test(phase) and valid
    run.write("finish",valid=valid,elapsed=sync_time()-t0)
    return valid


@torch.no_grad()
def main(a):
    assert not a.smoke or a.out.resolve()!=(RESULTS/"suite").resolve()
    check()
    p,r=a.pr,a.run
    build,ops=load(p)
    with session(a.out/f"{p}-{r}.jsonl.gz",seed(p,r),[HERE/f for f in FILES]) as run:
        run.tags=dict(pr=p,run=r)
        run.write("plan",build=build,smoke=a.smoke)
        cases=sequence(p,r)
        wrong=[]
        for pos,q in enumerate(cases):
            run.tags=dict(pr=p,run=r,position=pos,index=q["index"])
            run.write("case",params=q)
            if not measure(run,q,r,ops,a.smoke):
                wrong.append(q["index"])
            if pos%50==0:
                print(p,r,pos+1,len(cases),wrong[:6],flush=True)
        run.tags=dict(pr=p,run=r)
        run.write("summary",total=len(cases),wrong=wrong)
        print("Complete",p,r,len(cases),len(wrong),wrong[:20])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--pr",required=True,type=int,choices=tuple(PLANS))
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"suite")
    main(parser.parse_args())
