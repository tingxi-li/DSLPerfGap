"""T2. Controlled previous calls in llama.cpp and ONNX Runtime."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from . import ggml,ort
from .build import HERE,RESULTS
from .lm_inputs import signature
from .preceding_inputs_design import PHASE,STUDIES,draw,initial,ordering,params,sequence
from .predecessor import bench,prepare
from .predecessor_design import BLOCKS,BODY,COUNT,conditions,ident

FILES=tuple(dict.fromkeys(("preceding_inputs.py","preceding_inputs_design.py","PRECEDING_INPUTS.md",
                          "predecessor.py","predecessor_design.py","PREDECESSOR.md","lm_inputs.py",
                          *ggml.FILES,*ort.FILES)))


class IO:
    def reset(self):
        # Each output is overwritten. As in I–J, no output clear inside a schedule.
        pass

    def poison(self,k):
        for y in self.outputs[k]:
            y.fill_(float("nan") if y.is_floating_point() else -1)

    def intact(self):
        return all(torch.equal(x,y) for x,y in self.copies)


class GG(IO):
    def __init__(self,q,stack):
        p=self.pr=q["pr"]
        x,z,self.ref=ggml.tensors(p,q)
        self.copies=[(t,t.clone()) for t in (x,z) if t is not None]
        self.outputs={k:[torch.empty_like(self.ref,memory_format=torch.contiguous_format)] for k in BODY}
        self.info=dict(input=signature([a for a,b in self.copies]),numel=self.ref.numel(),dtype=str(x.dtype))
        self.forward={k:ggml.args(p,q,BODY[k],x,z,y) for k,(y,) in self.outputs.items()}

    def check(self,k):
        return ggml.compare(self.pr,self.outputs[k][0],self.ref)

    def agree(self):
        def same(k):
            a=self.outputs[k][0]
            b=self.outputs[BODY[k]][0]
            return torch.equal(ggml.canon(self.pr,a),ggml.canon(self.pr,b))
        return all(same(k) for k in BODY) and not ggml.compare(
            self.pr,self.outputs["new"][0],self.outputs["old"][0])["wrong"]


class Ort(IO):
    def __init__(self,q,stack):
        self.guards,self.extra,self.meta=[],[],[]
        xs,self.ref=ort.tensors(q)
        def allocate(v):
            return ort.guarded(v.shape,v.dtype,v.device,self.guards,q["offset"])
        inputs=[allocate(v).copy_(v) for v in xs]
        self.copies=list(zip(inputs,xs,strict=True))
        self.outputs={k:[allocate(y) for y in self.ref] for k in BODY}
        self.info=dict(input=signature(inputs),input_prefix=ort.stamp(inputs),numel=sum(y.numel() for y in self.ref))
        assert self.info["numel"]==q["size"]
        self.forward={k:ort.bind(stack,q,BODY[k],inputs,self.outputs[k],self.guards,self.extra,self.meta)
                      for k in BODY}

    def check(self,k):
        return dict(wrong=sum(int(t.ne(u).sum()) for t,u in zip(self.outputs[k],self.ref,strict=True)
                              if not torch.equal(t,u)))

    def agree(self):
        return all(torch.equal(v,w) for k in BODY
                   for v,w in zip(self.outputs[k],self.outputs[BODY[k]],strict=True))

    def intact(self):
        return (super().intact() and all(torch.equal(a,b) for a,b in self.meta)
                and all(bool((torch.cat([v for v in self.guards if v.dtype==dt])==
                              (True if dt==torch.bool else 25)).all())
                        for dt in sorted({t.dtype for t in self.guards},key=str)))


def one(run,study,q,r,events,stack,smoke):
    start=sync_time()
    order,phases,plan=ordering(q,r)
    value=draw(study,q,r)
    torch.manual_seed(value)
    task=(GG if study=="ggml" else Ort)(q,stack)
    run.write("case",params=params(study,q),draw=value,info=task.info,capture=order,phases=phases)
    jobs,nodes={},{}
    for k in order:
        task.poison(k)
        task.forward[k]()
        sync_time()
        if PHASE[study]=="graph":
            g=torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            task.forward[k]()
            g.capture_end()
            g.instantiate()
            nodes[k]=ggml.launches(g)
            jobs[k]=g.replay
        else:
            jobs[k]=task.forward[k]
    run.write("setup",nodes=nodes,allocated=torch.cuda.memory_allocated())

    def check(stage):
        quality={}
        for p,k in run.order(list(conditions())):
            task.poison(k)
            prepare(run,task,jobs,p)
            jobs[k]()
            quality[ident(p,k)]=task.check(k)
        intact=task.intact()
        agree=task.agree()
        ok=intact and agree and all(not a["wrong"] for a in quality.values())
        run.write("check",stage=stage,valid=ok,intact=intact,agree=agree,checks=quality)
        return ok

    passed=check("before")
    if passed and not smoke:
        for ph in phases:
            bench(run,task,jobs,events,ph,plan[ph])
    ok=check("after") and passed
    run.write("finish",valid=ok,elapsed=sync_time()-start,hw=telemetry())
    return ok


@torch.inference_mode()
def main(args):
    study,r=args.source,args.run
    cases=sequence(study,r)
    prs=sorted({q["pr"] for q in cases})
    with session(args.out/f"{study}-{r}.jsonl.gz",initial(study,r),[HERE/t for t in FILES]) as run:
        builds=({p:{k:ggml.library(p,k)[1] for k in ("old","new")} for p in prs}
                if study=="ggml" else ort.manifest())
        run.write("configuration",source=study,run=r,smoke=args.smoke,builds=builds,versions=prs)
        events=[]
        if not args.smoke:
            for _ in range(BLOCKS*max(COUNT.values())):
                pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                for e in pair:
                    e.record()
                events.append(pair)
        invalid=[]
        for j,q in enumerate(cases):
            run.tags=dict(pr=q["pr"],index=q["index"],run=r,position=j)
            with ExitStack() as stack:
                if not one(run,study,q,r,events,stack,args.smoke):
                    invalid.append([q["pr"],q["index"]])
            if j%10==0:
                print("Earlier",study,r,j+1,len(cases),q["pr"],q["index"],invalid,flush=True)
        run.tags={}
        run.write("complete",n=len(cases),invalid=invalid)
        print("Complete",study,r,len(cases),"invalid",invalid)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2),required=True)
    p.add_argument("--source",choices=STUDIES,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"preceding_inputs")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
