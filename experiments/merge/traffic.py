"""Exact length census at layer one and probability sample at complete-model scope."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.assets import HASHES
from experiments.pilot.common import session, sync_time, telemetry
from experiments.pilot.decode import tokens as ordered
from .backend import Call, FILES as BACKEND, load, metadata, model, node_summary, records
from .backend_call import evaluate
from .backend_check import decode, expect
from .backend_design import LIMITS
from .backend_integrity import integrity
from .build import HERE, RESULTS
from .lm import capture
from .lm_inputs import signature
from .score_path_call import cache_hash
from .traffic_design import (ARMS, BLOCKS, FILES, KINDS, MAX_N, MODELS, PR, REV, document, order,
                             params, seed, tokens, verify)

CODE = (*BACKEND, "TRAFFIC.md", "traffic.py", "traffic_design.py", "traffic_docs.csv",
        "traffic_draws.csv", "traffic_lengths.csv", "backend_check.py", "../pilot/decode.py")


def source(net, op, ids):
    """One native causal pass, using the released attention and weights at every layer."""
    saved = []
    entry = op.m.ALL_ATTENTION_FUNCTIONS["sdpa"]
    def observe(mod, q, k, v, mask, **kw):
        out = entry(mod, q, k, v, mask, **kw)
        if mod.layer_idx==0:
            saved.append((ordered(q), ordered(k), ordered(v), out[0][0].contiguous()))
        return out
    with patch.object(op.m,"ALL_ATTENTION_FUNCTIONS",{"sdpa":observe}):
        result = net(input_ids=ids,use_cache=True,logits_to_keep=1)
    legacy = result.past_key_values.to_legacy_cache()
    inputs, = saved
    assert len(legacy)==op.layers
    assert all(x.shape==(MAX_N,h,op.d) for x,h in zip(inputs,(op.h,op.kv,op.kv,op.h),strict=True))
    assert all(torch.equal(ordered(x),y) for x,y in zip(legacy[0],inputs[1:3],strict=True))
    assert all(bool(torch.isfinite(z).all()) for z in (*inputs,result.logits))
    return legacy,inputs


class Inference:
    def __init__(self, k, r, phase, smoke, net, modules):
        self.phase = phase
        self.local = phase=="local"
        self.ids = torch.tensor([tokens(k,r,smoke)],device="cuda",dtype=torch.long)
        self.op = op = Call(net,params(k),modules)
        self.legacy,self.first = source(net,op,self.ids)
        self.mask = op.mask
        self.length = MAX_N
        self.use = 1 if self.local else op.layers
        self.pages = op.linear[:self.use]
        self.pages.fill_(17.)
        for i,cache in enumerate(self.legacy[:self.use]):
            for j,z in enumerate(cache):
                self.pages[i,j,:MAX_N].copy_(ordered(z))
        self.orig = self.pages.clone()
        self.snap = cache_hash(self.legacy)
        self.before = signature(self.first)
        self.fn = getattr(op,phase)

    def select(self, n):
        op = self.op
        assert 2<=n<=MAX_N
        self.length = n
        op.n, op.start = n, n-1
        op.ids.copy_(self.ids[:,n-1:n])
        op.pos.fill_(n-1)
        op.info.kv_seqlens.fill_(n)
        op.info.kv_flatten_size = n
        # Direct calls check the actual attention mask shape. The historical
        # single-query path consumes the device length, not the dense mask.
        op.mask = self.mask[...,:n]
        if self.local:
            for out, inp in zip(op.inputs,self.first[:3],strict=True):
                out.copy_(inp[n-1:n])
            return self.first[3][n-1:n]
        op.legacy = tuple(tuple(v[:,:,:n-1] for v in pair) for pair in self.legacy)
        logits,_ = op.observe()
        return logits

    def poison(self, value):
        n = self.length
        self.pages[:,:,n-1:n+64].fill_(value)
        self.pages[:,:,n-1].fill_(torch.nan)

    def written(self):
        n = self.length
        return (all(torch.equal(self.pages[0,i,n-1:n],x) for i,x in enumerate(self.op.inputs[1:]))
                and bool(torch.isfinite(self.pages[:,:,n-1]).all()))

    def clear(self):
        n = self.length
        self.pages[:,:,n-1:n+64].copy_(self.orig[:,:,n-1:n+64])
        assert torch.equal(self.pages,self.orig)
        assert self.op.info.kv_seqlens.item()==n and self.op.pos.item()==n-1

    def seal(self):
        assert cache_hash(self.legacy)==self.snap and signature(self.first)==self.before

    def collect(self, run):
        self.select(MAX_N)
        self.graphs,self.out = {},{}
        for a in run.order(ARMS):
            f = partial(self.fn,a)
            for _ in range(3):
                f()
            sync_time()
            replay,cmds = capture(f)
            self.graphs[a] = replay
            self.out[a] = replay()
            assert self.written()
            report = node_summary(cmds)
            assert decode(report)==expect(self.op.q,self.phase,a)
            run.write("setup",arm=a,plan=report,assignment=self.op.trace.get(a))
        self.clear()

    def replay(self, run, padding):
        matched = {}
        for a in run.order(ARMS):
            self.poison(padding)
            self.out[a].fill_(torch.nan)
            self.graphs[a]()
            assert self.written()
            matched[a] = torch.equal(self.out[a],self.direct[a])
        return matched

    def case(self, run, row, smoke):
        ref = self.select(row["n"])
        q = self.op
        original = q.check_input()
        self.direct = {}
        for a in run.order(ARMS):
            self.poison(13 if a!="aa" else -5)
            self.direct[a] = self.fn(a)
            assert self.written()
        quality = {a:dict(old=evaluate(y,self.direct["old"],self.phase),
                          stock=evaluate(y,ref,self.phase),output=signature((y,)))
                   for a,y in self.direct.items()}
        before = self.replay(run, -19)
        run.write("check",phase=self.phase,request=row,quality=quality,before=before,inputs=original,
                  reference=signature((ref,)))
        if not smoke:
            run.bench(self.graphs,self.phase,blocks=BLOCKS[self.phase],warm=2)
        else:
            for a in run.order(ARMS):
                self.graphs[a]()
        terminal = {a:torch.equal(self.out[a],v) for a,v in self.direct.items()}
        assert self.written()
        after = self.replay(run,23)
        self.clear()
        assert q.check_input()==original
        decisions = {a:integrity(q.q,self.phase,a,quality[a],before,terminal,after,False) for a in ARMS}
        ok = all(v["valid"] for v in decisions.values())
        run.write("replay",phase=self.phase,terminal=terminal,after=after,decisions=decisions,valid=ok)
        return ok


@torch.no_grad()
def main(k, r, phase, folder, smoke):
    verify()
    schedule = order(k,r,phase,smoke)
    dest = folder/f"{phase}-{k}-{r}.jsonl.gz"
    with session(dest,seed(k,r,phase),[(HERE/f).resolve() for f in CODE]) as run:
        start = sync_time()
        net = model(k,"fp16")
        modules = load()
        torch.cuda.reset_peak_memory_stats()
        exp = Inference(k,r,phase,smoke,net,modules)
        run.tags = dict(pr=PR,model=k,run=r,scope=phase)
        run.write("configuration",params=params(k),metadata=metadata(net),source=records(),
                  revision=REV,files=FILES,limits=LIMITS,input=document(k,r,smoke),corpus=HASHES["data.zip"],
                  cache=exp.snap,first=exp.before,smoke=smoke,ncases=len(schedule))
        exp.collect(run)
        bad = []
        for i,t in enumerate(schedule):
            run.tags["index"] = i
            good = exp.case(run,t,smoke)
            if not good:
                bad.append(i)
            if i%100==0 or smoke:
                print(k,r,phase,i,t["n"],round(sync_time()-start,2),len(bad),flush=True)
            run.tags.pop("index")
        exp.seal()
        run.write("complete",invalid=bad,peak=torch.cuda.max_memory_allocated(),hw=telemetry())
        print("Complete",k,r,phase,len(schedule),"outside checks",len(bad),round(sync_time()-start,2),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--phase",choices=KINDS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"traffic")
    a = p.parse_args()
    main(a.model,a.run,a.phase,a.out,a.smoke)
