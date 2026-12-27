"""Two decoding contexts of the same Qwen3 model, one history per request."""
from argparse import ArgumentParser
from functools import partial
import gc
from pathlib import Path

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import session,sync_time,telemetry
from .backend import Call,FILES as BACKEND,load,metadata,model,node_summary,records
from .backend_call import evaluate
from .backend_check import decode,expect
from .build import HERE,RESULTS
from .lm import capture
from .mix_design import ARMS,B,SETS
from .mix_decode_design import AXIS,GRID,PR,VALUES,inputs,order,seed,trials
from .mix_forward import preflight,events,measurements
from .mix_graphs import fingerprint

FILES=(*BACKEND,"MIX_DECODE.md","MIX.md","mix_decode.py","mix_decode_design.py","mix_decode_inputs.csv",
       "mix_decode_forecasts.csv","mix_forward.py","mix_graphs.py","mix_design.py","backend_check.py")


class Decoder:
    def __init__(self,run,net,data,j,modules):
        self.run=run
        self.j=j
        self.obj=Call(net,GRID[j],modules)
        self.graphs={}
        self.update(data)
        for arm in run.order(ARMS[:3]):
            f=partial(self.obj.full,arm)
            for _ in range(3):
                f()
            sync_time()
            fn,nodes=capture(f)
            out=fn()
            report=node_summary(nodes)
            assert decode(report)==expect(self.obj.q,"full",arm)
            self.graphs[arm]=(fn,out)
            run.write("setup",phase="sequence",arm=arm,plan=report)

    def update(self,data):
        obj=self.obj
        obj.assign(data.tolist())
        self.gold,_=obj.observe()
        self.before=obj.check_input()
        self.direct={}
        for a in ("old","aa","new"):
            obj.poison(11)
            self.direct[a]=obj.full(a)
        assert torch.equal(self.direct["old"],self.direct["aa"]) and obj.prefix_ok()

    def validate(self,slot,stage):
        obj=self.obj
        if stage!="last":
            for a,(fn,y) in self.graphs.items():
                obj.poison(23 if a=="aa" else -19)
                y.fill_(torch.nan)
                fn()
                assert all(torch.equal(obj.linear[0,i,obj.start:obj.n],t)
                           for i,t in enumerate(obj.inputs[1:]))
                assert torch.isfinite(obj.linear[:,:,obj.start:obj.n]).all()
        assert obj.prefix_ok() and self.before==obj.check_input()
        old=self.direct["old"]
        for a,(_,y) in self.graphs.items():
            pair=evaluate(y,old,"full")
            ref=evaluate(y,self.gold,"full")
            matched=torch.equal(y,self.direct[a])
            self.run.write("check",slot=slot,endpoint=self.j,stage=stage,arm=a,reference=ref,pair=pair,
                           replay=matched,same_top1=pair["top"],top1=ref["top"],
                           valid=matched and pair["valid"] and ref["valid"] and (a=="new" or pair["exact"]))


@torch.no_grad()
def main(r,dest,smoke):
    m="q3"
    with session(dest/f"{m}-{r}.jsonl.gz",seed(m,r),[HERE/k for k in FILES]) as run:
        run.tags=dict(model=m,pr=PR[m],run=r)
        torch.cuda.reset_peak_memory_stats()
        net=model(m,"fp16")
        modules=load()
        docs=[torch.tensor(v,dtype=torch.long) for v in inputs(r)]
        assert len(docs)==SETS*B
        run.write("configuration",axis=AXIS[m],values=VALUES[m],group_order=order(m,r),smoke=smoke,
                  source=records(),metadata=metadata(net),corpus=HASHES["data.zip"],params=GRID)
        bank={}
        timers=None if smoke else events()
        for g in order(m,r):
            run.tags.update(group=g)
            start=sync_time()
            values=docs[g*B:(g+1)*B]
            if not bank:
                for i,j in run.order([(i,j) for i in range(B) for j in range(2)]):
                    run.tags.update(slot=i,endpoint=j)
                    bank[i,j]=Decoder(run,net,values[i],j,modules)
                del run.tags["slot"],run.tags["endpoint"]
            else:
                for (i,_),obj in bank.items():
                    obj.update(values[i])
            for (i,_),obj in bank.items():
                obj.validate(i,"before")
            run.write("resident",inputs=[fingerprint(t) for t in values],seconds=sync_time()-start,
                      data=[dict(slot=i,endpoint=j,sha=obj.before) for (i,j),obj in bank.items()],hw=telemetry())
            schedule=list(trials(m,r,g))
            preflight(schedule,bank)
            if not smoke:
                measurements(run,bank,timers,schedule)
            for stage in ("last","after"):
                for (i,_),obj in bank.items():
                    obj.validate(i,stage)
            run.write("complete",constant=True,allocated=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("Set",m,r,g,round(sync_time()-start,2),round(torch.cuda.max_memory_allocated()/2**30,2),
                  flush=True)
            gc.collect()
        del run.tags["group"]
        run.write("end",hw=telemetry())
        print("Complete",m,r,round(sync_time()-run.t0,2),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"mix_decode")
    cli.add_argument("--smoke",action="store_true")
    x=cli.parse_args()
    assert not x.smoke or x.out.resolve()!=(RESULTS/"mix_decode").resolve()
    main(x.run,x.out,x.smoke)
