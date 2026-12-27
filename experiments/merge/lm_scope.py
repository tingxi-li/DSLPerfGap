"""Gated MLP and RMSNorm deployments across decoder geometry and replacement scope."""
import argparse
from contextlib import ExitStack
import gc
import math
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import tvm_ffi

from experiments.pilot.assets import digest, REV, CORPUS, HASHES
from experiments.pilot.common import compare, load_py, session, sync_time, telemetry
from .build import HERE, RESULTS, ENTRIES, entries, setup
from .control_build import load_one
from .decode_step import Step, select
from .fi_build import load, records
from .site_assets import language_model, model_info, text_rows

MODELS = ("tiny", "qwen", "q3", "smol17", "q25_3")
PR = (4733, 5614, 29512, 26234, 27931)
NATIVE = {26234: 129, 27931: 131, 29512: 136}
CASES = (("decode", 1), ("decode", 16), ("decode", 64),
         ("prefill", 128), ("prefill", 512), ("prefill", 2048))
FILES = ("LM.md", "lm_scope.py", "fi_build.py", "dispatch.csv", "control_build.py", "build.py",
         "decode_step.py", "site_assets.py", "models.py", "resources.csv", "locked.sh")


def operators(pr):
    if pr in NATIVE:
        i = NATIVE[pr]
        setup(i)
        root = ENTRIES/entries()[i]
        meta = dict(task=entries()[i], revision=REV,
                    hashes={p.name: digest(p) for p in root.glob("*.py")})
        ops = dict(old=load_py("lm_old", root/"source.py").source_impl,
                   new=load_py("lm_new", root/"target.py").optimized_impl)
    else:
        ops = dict(old=load(pr, "before"), new=load(pr, "after"))
        meta = dict(git=records()[pr])
        if pr == 4733:
            ops["trim"] = load_one("new_trim")
            meta["control"] = digest(RESULTS/"control_builds.csv")
    return meta, ops


class Stack:
    def __init__(self, net, pr, ops):
        self.net, self.pr, self.ops = net, pr, ops
        self.rms = pr in (26234, 27931)
        self.mods, self.packed = [], {}
        layers = net.model.layers
        for block in layers:
            if self.rms:
                self.mods.extend([block.input_layernorm, block.post_attention_layernorm])
            else:
                m = block.mlp
                assert net.config.hidden_act == "silu" and m.gate_proj.bias is m.up_proj.bias is None
                self.packed[m] = torch.cat([m.gate_proj.weight, m.up_proj.weight], 0).contiguous()
                self.mods.append(m)
        if self.rms:
            self.mods.append(net.model.norm)
        self.middle = layers[len(layers)//2]
        self.site = self.middle.post_attention_layernorm if self.rms else self.middle.mlp
        names = {m: name for name, m in net.named_modules()}
        self.names = [names[m] for m in self.mods]
        self.n = len(self.mods)
        self.plans = dict(old={}, aa={}, first={0: "new"}, middle={self.mods.index(self.site): "new"},
                          last={self.n-1: "new"})
        for name, end in [("quarter", math.ceil(self.n/4)), ("half", math.ceil(self.n/2)),
                          ("all", self.n)]:
            self.plans[name] = {i: "new" for i in range(end)}
        if pr == 4733:
            self.plans["trim"] = {i: "trim" for i in range(self.n)}

    def prepare(self, m, x):
        return x if self.rms else F.linear(x, self.packed[m])

    def kernel(self, m, x, arm):
        z = x.view(-1, x.size(-1))
        if self.rms:
            if arm == "stock":
                return m(x)
            eps = dict(eps=m.variance_epsilon) if self.pr == 26234 else dict(epsilon=m.variance_epsilon)
            return self.ops[arm](x=z, weight=m.weight, **eps).view_as(x)
        d = z.shape[-1]//2
        if arm == "stock":
            out = m.act_fn(z[:, :d])*z[:, d:]
        else:
            out = torch.empty((z.size(0), d), dtype=z.dtype, device=z.device)
            if self.pr == 29512:
                self.ops[arm](out=out, input=z)
            else:
                self.ops[arm](out, z, False)
        return out.view(*x.shape[:-1], d)

    def call(self, mod, x, arm):
        if arm == "stock":
            return mod(x)
        result = self.kernel(mod, self.prepare(mod, x), arm)
        return result if self.rms else mod.down_proj(result)

    def module(self, x, arm):
        value = self.call(self.site, x, arm)
        return self.middle.mlp(value) if self.rms else value

    def forward(self, fn, plan, collect=None):
        if plan == "stock":
            return fn()
        indices = []

        def use(index, x):
            mod = self.mods[index]
            if collect is not None and mod is self.site:
                collect.append(x.clone())
            indices.append(index)
            return self.call(mod, x, plan.get(index, "old"))

        with ExitStack() as stack:
            for i, mod in enumerate(self.mods):
                stack.enter_context(patch.object(mod, "forward", lambda x, idx=i: use(idx, x)))
            out = fn()
        assert indices == list(range(self.n))
        return out


class Prefill:
    def __init__(self, net, data):
        self.net, self.data = net, data.cuda()

    def __call__(self):
        return self.net(input_ids=self.data, use_cache=False, logits_to_keep=1).logits

    def update(self, data):
        self.data.copy_(data)
        return self()

    def poison(self):
        pass


def verify(run, request, phase, arm, y, baseline, anchor):
    pair, ref = compare(y, baseline), compare(y, anchor)
    limit = .005 if phase == "full" else .002
    if phase == "full":
        best = y.argmax(-1)
        for scores, other in [(pair, baseline), (ref, anchor)]:
            scores["predictions"] = best.numel()
            scores["same_top1"] = int(best.eq(other.argmax(-1)).sum())
    run.write("check", request=request, phase=phase, arm=arm, pair=pair, reference=ref,
              passed=pair["finite"] and pair["rel_l2"] <= limit,
              anchor_ok=ref["finite"] and ref["rel_l2"] <= limit)


def measure(run, stack, path, batches):
    step = (Step if path == "decode" else Prefill)(stack.net, batches[0])
    collect = []
    stack.forward(step, {}, collect=collect)
    x, = collect
    sample = stack.prepare(stack.site, x).clone()
    run.write("trace", layers=len(stack.net.model.layers), sites=stack.names,
              middle=stack.mods.index(stack.site), shape=list(sample.shape),
              d=sample.size(-1) if stack.rms else sample.size(-1)//2, plans=stack.plans)
    local = list(stack.ops)+["aa"]
    maps = dict(op=lambda a: stack.kernel(stack.site, sample, a),
                module=lambda a: stack.module(x, a))
    graphs = {}
    for phase, f in maps.items():
        graphs[phase] = run.capture({a: lambda a=a: f("old" if a == "aa" else a)
                                     for a in local}, phase)
    graphs["full"] = run.capture({k: lambda k=k: stack.forward(step, stack.plans[k])
                                  for k in stack.plans}, "full")
    for j, batch in enumerate(batches):
        t0 = sync_time()
        dynamic = step.update(batch)
        stock = step()
        collect = []
        old = stack.forward(step, {}, collect=collect)
        x.copy_(collect[0])
        sample.copy_(stack.prepare(stack.site, x))
        refs = {key: fn("stock") for key, fn in maps.items()}
        refs["full"] = stock
        run.write("collect", request=j, seconds=sync_time()-t0, dynamic=compare(stock, dynamic))
        for phase in run.order(graphs):
            g = graphs[phase]
            for replay, _ in g.values():
                if phase == "full":
                    step.poison()
                replay()
            for name, (_, y) in g.items():
                verify(run, j, phase, name, y, g["old"][1], refs[phase])
            if phase == "full":
                verify(run, j, phase, "eager", old, g["old"][1], refs[phase])
            for prep in run.order(["repeat", "evict"] if phase == "op" else [None]):
                run.bench({a: v[0] for a, v in g.items()}, phase, prep=prep, request=j,
                          blocks={"op": 21, "module": 15, "full": 11}[phase])
    run.write("complete", peak=torch.cuda.max_memory_allocated(), hw=telemetry())


@torch.inference_mode()
def main(args):
    file = args.out/f"{args.pr}-{args.model}-{args.run}.jsonl.gz"
    seed = 821120+args.run*10000+MODELS.index(args.model)*100+PR.index(args.pr)
    code = [str(HERE/f) for f in FILES]
    with session(file, seed, code) as run, tvm_ffi.use_torch_stream():
        meta, ops = operators(args.pr)
        net = language_model(args.model, torch.float16).cuda()
        stack = Stack(net, args.pr, ops)
        run.tags = dict(pr=args.pr, model=args.model, run=args.run)
        run.write("configuration", record=meta, model_info=model_info(args.model),
                  corpus=CORPUS, data=HASHES["data.zip"], ffi=tvm_ffi.__version__, smoke=args.smoke)
        count = 1 if args.smoke else 6
        docs, batches = text_rows(args.model, args.run, count, 1, 2048, reserve=64, stride=8)
        for phase, n in run.order([CASES[1], CASES[3]] if args.smoke else CASES):
            run.tags.update(path=phase, batch=n if phase == "decode" else 1,
                            tokens=1 if phase == "decode" else n)
            if phase == "decode":
                ids, requests = select(args.model, args.run, n, count)
            else:
                ids, requests = docs, [batch[:, :n].contiguous() for batch in batches]
            run.write("requests", ids=ids)
            print(run.tags, flush=True)
            torch.cuda.reset_peak_memory_stats()
            measure(run, stack, phase, requests)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--pr", type=int, choices=PR, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"lm_scope")
    main(p.parse_args())
