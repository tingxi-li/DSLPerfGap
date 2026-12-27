"""Q. Reuse the original pre-timing input generation and quality checks."""
from functools import partial

import torch

from . import aten,lanes
from .chain_design import ARMS
from .lm_extract import load as lm_load
from .lm_inputs import Task
from .lanes_inputs import TAG


def historical(study,p):
    if study=="lm":
        ledger,operators={},{}
        for s in ("old","new"):
            ledger[s],_,operators[s]=lm_load(p,s)
        return ledger,operators
    return (aten if study=="aten" else lanes).load(p)


class AT:
    def __init__(self,q,r,ops):
        self.args,self.guards=aten.make_inputs(q,r)
        self.pristine=[x.clone() for x in self.args]
        self.ref=aten.reference(q,self.args)
        self.q=q
        self.payload=dict(hashes=[aten.fingerprint(x) for x in self.args],
                          layout=[x.data_ptr()%32 for x in self.args])
        self.calls={k:partial(ops["old" if k=="aa" else k],*self.args,q["groups"],aten.EPS) for k in ARMS}

    def reset(self):
        pass

    def check(self,y):
        receipts=aten.test_output(y,self.ref,self.q)
        return dict(valid=all(x["valid"] for x in receipts),receipts=receipts)

    def intact(self):
        return aten.same(self.args,self.pristine) and all(bool(torch.all(g==(True if g.dtype==torch.bool else 25)))
                                                       for g in self.guards)


class Auxiliary:
    def __init__(self,q,r,ops):
        args,self.ref,self.guards,meta=lanes.make_inputs(q,r)
        y,x,a,p=args
        self.original=(x,a)
        self.copies=(x.clone(),a.clone())
        ip=q["op"]=="triangle" and bool(p[2])
        self.payload=dict(meta=meta,inplace=ip,layout=[v.data_ptr()%16 for v in (x,a,y)])
        self.reset=partial(y.copy_,x) if ip else partial(y.fill_,float("nan") if y.is_floating_point() else -127)
        def forward(side):
            ops[side](*args)
            return y
        self.calls={k:partial(forward,"old" if k=="aa" else k) for k in ARMS}

    def check(self,y):
        return dict(valid=lanes.equal(y,self.ref))

    def intact(self):
        return all(lanes.equal(u,v) for u,v in zip(self.original,self.copies,strict=True)) and all(
            bool((t==TAG).all()) for t in self.guards)


class Engine:
    def __init__(self,q,r,ops):
        t=Task(q,r)
        self.payload=dict(meta=t.meta)
        self.reset=t.reset
        self.check=t.compare
        self.intact=t.intact
        self.calls={k:partial(t.call,ops["old" if k=="aa" else k]) for k in ARMS}


TASKS={"aten":AT,"lanes":Auxiliary,"lm":Engine}
