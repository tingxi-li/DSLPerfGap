"""The same three whole-forward contracts as sites, kv_history and air_model."""
from hashlib import sha256

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import compare
from .mix_design import B,VALUES,SETS,rows
from .mix_inputs import manifest
from .site_assets import language_model,images,model_info,vision_model


def fingerprint(x):
    return sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


def tag(model,r):
    parts=list(manifest(model,r))
    expected=[v for g in range(SETS) for v in rows(model,r,g)]
    assert [{k:str(v) for k,v in row.items()} for row,_ in parts]==expected
    b=1 if model=="tiny" else 16
    slot=[parts[j:j+b] for j in range(0,len(parts),b)]
    assert len(slot)==SETS*B
    if model=="resnet":
        return [[int(row["source"]) for row,_ in q] for q in slot]
    return [torch.tensor([ids for _,ids in q],dtype=torch.long) for q in slot]


class Pair:
    def __init__(self,run,model,data,j,fn):
        self.run=run
        self.j=j
        self.model=model
        self.value=VALUES[model][j]
        self.static=data.clone().cuda()
        self.args=fn
        self.graphs=None

    def update(self,data):
        raise NotImplementedError

    def check(self,y,old):
        raise NotImplementedError

    def clear(self):
        pass

    def capture(self):
        self.graphs=self.run.capture({k:lambda k=k:self.execute(k) for k in ("old","aa","new")},"sequence")

    def validate(self,slot,stage):
        if stage!="last":
            for f,out in self.graphs.values():
                for x in (out if isinstance(out,tuple) else (out,)):
                    x.fill_(float("nan"))
                self.clear()
                f()
        old=self.graphs["old"][1]
        for arm,(_,out) in self.graphs.items():
            self.run.write("check",slot=slot,endpoint=self.j,stage=stage,arm=arm,**self.check(out,old))


class Resnet(Pair):
    def __init__(self,run,net,data,j,functions):
        from .sites import System
        super().__init__(run,"resnet",data[:VALUES["resnet"][j]],j,functions)
        unit=System("gn","resnet",net,functions)
        unit.forward(self.static,{},collect=True)
        assert len(unit.order)==53
        plans=unit.plans()
        self.plans={k:plans[k] for k in ("old","aa","all")}
        self.net=unit
        # Slot activations are only used to recover the call order.
        unit.slots.clear()
        self.update(data)
        self.capture()

    def update(self,data):
        self.static.copy_(data[:self.value])
        self.gold=self.net.base(self.static)

    def execute(self,label):
        return self.net.forward(self.static,self.plans["all" if label=="new" else label])

    def check(self,y,old):
        from .sites import modelcheck
        out=modelcheck(y,old,self.gold)
        return dict(valid=out["passed"],pair=out["pair"],reference=out["stock"])


class Paged(Pair):
    def __init__(self,run,net,data,j,git):
        from .attention_scope import plans
        from .kv_git import HistoricalPages
        q=VALUES["tiny"][j]
        super().__init__(run,"tiny",data[:, -q:],j,git)
        self.net=net
        self.pos=torch.arange(2048-q,2048,device="cuda")
        self.mask=(torch.arange(2048,device="cuda")[None]<=self.pos[:,None])[None,None]
        self.cache=HistoricalPages(net,2048,q,git=git)
        assert self.cache.n==22
        self.plan=plans(self.cache.n)
        self.update(data)
        self.capture()

    def update(self,data):
        from .attention_scope import reference
        tokens=data.cuda()
        self.static.copy_(tokens[:,-self.value:])
        _,self.gold,history=reference(self.net,tokens,self.value,())
        self.cache.load(history)

    def clear(self):
        self.cache.clear_suffix()

    def execute(self,label):
        from .attention_scope import forward
        return forward(self.net,self.static,self.pos,self.mask,self.cache,self.args.operators,self.plan[label])

    def check(self,y,old):
        ref=compare(y,self.gold)
        pair=compare(y,old)
        return dict(valid=ref["finite"] and ref["rel_l2"]<=.005,reference=ref,pair=pair,
                    top1=torch.equal(y.argmax(-1),self.gold.argmax(-1)),
                    same_top1=torch.equal(y.argmax(-1),old.argmax(-1)))


class TopP(Pair):
    def __init__(self,run,net,data,j,air):
        from .decode_step import Step
        super().__init__(run,"qwen",data,j,air)
        self.net=Step(net,self.static)
        self.update(data)
        self.capture()

    def update(self,data):
        from .air import oracle
        self.static.copy_(data)
        dynamic=self.net.update(self.static).squeeze(1)
        self.logits=self.net().squeeze(1)
        self.dynamic=compare(self.logits,dynamic)
        self.gold=oracle(self.logits.float().softmax(-1),self.value)

    def clear(self):
        self.net.poison()

    def execute(self,label):
        scores=self.net().squeeze(1)
        return scores,self.args.apply(label,scores.float().softmax(-1),self.value)

    def check(self,y,old):
        from .air import fidelity
        logits,prob=y
        anchor=fidelity(prob,self.gold)
        pair=fidelity(prob,old[1])
        same=torch.equal(self.logits,logits)
        return dict(valid=anchor["passed"] and pair["passed"] and same,reference=anchor,pair=pair,
                    same_logits=same,dynamic=self.dynamic)


def inputs(model,r):
    meta=model_info(model)
    original=tag(model,r)
    if model=="resnet":
        from .sites import op_functions,provenance,package_versions,CORPUS_HASH
        net=vision_model(model).cuda()
        config,values=images(net,original,224)
        info=dict(model_info=meta,versions=package_versions(),paths=provenance("gn"),source=CORPUS_HASH,
                  transform=config,trace=53)
        cls,op=Resnet,op_functions("gn")
    else:
        net=language_model(model,torch.float16).cuda()
        values=original
        info=dict(model_info=meta,source=HASHES["data.zip"])
        if model=="tiny":
            from .kv_git import Git
            from .kv_git_build import BEFORE,AFTER
            cls,op=Paged,Git()
            info.update(paths=op.hashes,before=BEFORE,after=AFTER,trace=22)
        else:
            from .air_build import Air,VERSIONS
            assert model=="qwen"
            cls,op=TopP,Air()
            info.update(paths=op.hashes,versions=VERSIONS,trace=1)
    assert len(values)==SETS*B and len({fingerprint(v) for v in values})==len(values)
    return cls,net,op,info,[values[i:i+B] for i in range(0,len(values),B)]
