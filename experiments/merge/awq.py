"""AWQ execution-path control using public W4A16 model weights."""
import argparse
from contextlib import ExitStack
import gc
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.pilot.assets import CORPUS, HASHES, digest
from experiments.pilot.common import load_py, session, telemetry, sync_time, compare
from .build import HERE, RESULTS
from .awq_assets import MODELS, load
from .awq_build import FOLDER, TAG
from .decode_step import Step
from .lm_scope import Prefill
from .native_build import load_one, records, ROOT
from .site_assets import text_rows

CASES = [(1, False), (1, True), (255, False), (255, True), (256, False),
         (257, False), (1024, False)]
FILES = ("AWQ.md", "awq.py", "awq_assets.py", "awq_build.py", "awq_weights.csv", "native_build.py",
         "native.csv", "models.py", "site_assets.py", "lm_scope.py", "decode_step.py", "locked.sh")


class AWQ:
    def __init__(self, net, matrices):
        self.net, self.matrices = net, matrices
        self.modules = dict(net.named_modules())
        self.ops = {k: load_one(63590, rev) for k, rev in (("old", "before"), ("new", "after"))}
        self.fixed = load_py(TAG, Path((FOLDER/"so.txt").read_text())).gemm
        self.method = SimpleNamespace(quant_config=SimpleNamespace(pack_factor=8))
        self.calls = []
        self.inputs = {}
        self.env = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
        ns = dict(torch=torch, envs=self.env, ops=SimpleNamespace(awq_gemm=self.gemm,
                                                                  awq_dequantize=self.dequant))
        source = (FOLDER/"method.py").read_text()
        exec(compile(source, "AutoAWQLinearMethod.apply", "exec"), ns)
        self.apply = ns["apply"]
        self.order = []
        self.plan = {}

    def dequant(self, *args):
        self.calls.append((self.current, "dequant", self.arm))
        return self.ops[self.arm](*args)

    def gemm(self, *args):
        self.calls.append((self.current, "gemm", "fixed"))
        return self.fixed(*args)

    def op(self, name, arm):
        return self.ops[arm](*self.matrices[name], 0, 0, 0)

    def proj(self, name, x, arm):
        self.current, self.arm = name, arm
        q, s, z = self.matrices[name]
        module = SimpleNamespace(qweight=q, scales=s, qzeros=z)
        return self.apply(self.method, module, x, self.modules[name].bias)

    def run(self, forward, plan, collect=False):
        self.calls = []
        def wrap(key):
            def inner(x):
                if collect and key == self.middle:
                    self.inputs[key] = x.detach().clone()
                return self.proj(key, x, plan.get(key, "old"))
            return inner
        with ExitStack() as ctx:
            for k in self.matrices:
                ctx.enter_context(patch.object(self.modules[k], "forward", wrap(k)))
            y = forward()
        order = [v[0] for v in self.calls]
        assert len(order) == len(self.matrices) and set(order) == set(self.matrices)
        assert order == self.order or not self.order
        self.order = order
        for name, path, arm in self.calls:
            assert path == ("dequant" if self.use else "gemm")
            assert arm == (plan.get(name, "old") if self.use else "fixed")
        return y

    def trace(self, forward, active, force):
        self.use = active
        self.env.VLLM_BATCH_INVARIANT = force
        self.middle = f"model.layers.{self.net.config.num_hidden_layers//2}.mlp.down_proj"
        self.run(forward, {}, True)
        n = len(self.order)
        nodes = {}
        for name in self.order:
            q, s, z = self.matrices[name]
            key = (tuple(q.shape), tuple(q.stride()), tuple(z.stride()), tuple(s.stride()))
            if key not in nodes:
                nodes[key] = dict(index=len(nodes), shape=list(q.shape), stride=list(q.stride()),
                                  dtype="AWQ INT4", width=q.size(1), size=q.numel()*8,
                                  count=0, sites=[])
            nodes[key]["count"] += 1
            nodes[key]["sites"].append(name)
        def first(k):
            return {name: "new" for name in self.order[:k]}
        self.plan = dict(old={}, aa={}, first=first(1), last={self.order[-1]: "new"},
                         quarter=first(math.ceil(n/4)), half=first(math.ceil(n/2)), all=first(n))
        return list(nodes.values())


def check(run, name, y, old, ref, **tags):
    contrast, reference = compare(y, old), compare(y, ref)
    if tags["phase"] == "full":
        for z, v in [(contrast, old), (reference, ref)]:
            z["predictions"] = y.size(0)
            z["same_top1"] = int(y.argmax(-1).eq(v.argmax(-1)).sum())
    run.write("check", **tags, arm=name, pair=contrast, reference=reference,
              passed=contrast["exact"] and contrast["finite"],
              anchor_ok=reference["finite"] and reference["rel_l2"] <= .005, exact=contrast["exact"])


def measure(run, system, n, force, batch):
    step = Step(system.net, batch[0]) if n == 1 else Prefill(system.net, batch[0])
    t0 = sync_time()
    nodes = system.trace(step, n >= 256 or force, force)
    run.write("trace", plan=system.plan, n=len(system.order), order=system.order,
              dequant=sum(kind == "dequant" for name, kind, side in system.calls),
              gemm=sum(kind == "gemm" for name, kind, side in system.calls),
              unique=len(nodes), signatures=nodes, collect_s=sync_time()-t0)
    guards = {}
    for k, plan in system.plan.items():
        system.run(step, plan)
        guards[k] = sum(side == "new" for name, kind, side in system.calls)
    run.write("switch", launches=guards)
    graphs = {}
    for i, node in enumerate(nodes):
        run.tags["index"] = i
        key = node["sites"][0]
        graphs["op", i] = run.capture({x: lambda a=x: system.op(key, "old" if a == "aa" else a)
                                       for x in ("old", "new", "aa")}, "op")
    del run.tags["index"]
    x = system.inputs[system.middle].clone()
    graphs["module", None] = run.capture({
        a: lambda a=a: system.proj(system.middle, x, "old" if a == "aa" else a)
        for a in ("old", "new", "aa")}, "module")
    graphs["full", None] = run.capture({
        a: lambda a=a: system.run(step, system.plan[a]) for a in system.plan}, "full")
    for j, ids in enumerate(batch):
        dynamic = step.update(ids)
        anchor = step()
        base = system.run(step, {}, True)
        x.copy_(system.inputs[system.middle])
        run.write("refresh", request=j, dynamic=compare(anchor, dynamic))
        refs = {("module", None): system.modules[system.middle](x), ("full", None): anchor}
        for i, node in enumerate(nodes):
            refs["op", i] = system.modules[node["sites"][0]].weight.T
        for key in run.order(graphs):
            phase, i = key
            tags = dict(request=j, phase=phase, index=i)
            g = graphs[key]
            for replay, out in g.values():
                if phase == "full":
                    step.poison()
                replay()
            for arm, (_, y) in g.items():
                check(run, arm, y, g["old"][1], refs[key], **tags)
            if phase == "full":
                check(run, "eager", base, g["old"][1], refs[key], **tags)
            modes = run.order(["repeat", "evict"]) if phase == "op" else [None]
            for mode in modes:
                run.bench({a: v[0] for a, v in g.items()}, prep=mode, **tags,
                          blocks=dict(op=31, module=15, full=11)[phase])
    run.write("complete", peak=torch.cuda.max_memory_allocated(), hw=telemetry())


@torch.inference_mode()
def main(args):
    path = args.out/f"{args.model}-{args.run}.jsonl.gz"
    seed = 1986541+args.run*200+MODELS.index(args.model)
    with session(path, seed, [str(HERE/f) for f in FILES]) as run:
        net, matrices, files = load(args.model)
        system = AWQ(net, matrices)
        labels, batches = text_rows(args.model, args.run, 1 if args.smoke else 6, 1, 1024,
                                     reserve=32, stride=8)
        run.tags = dict(pr=63590, model=args.model, run=args.run)
        binaries = {p.name: digest(Path((p/"so.txt").read_text().strip())) for p in
                    (FOLDER, ROOT/"nx_63590_before", ROOT/"nx_63590_after")}
        run.write("configuration", metadata=files, git=records()[63590], binaries=binaries,
                  tokens=labels, method=digest(FOLDER/"method.py"), smoke=args.smoke,
                  corpus=CORPUS, archive=HASHES["data.zip"])
        mismatch = []
        for name, mod in matrices.items():
            for k in ("old", "new"):
                if not torch.equal(system.op(name, k), system.modules[name].weight.T):
                    mismatch.append((name, k))
        run.write("verify", count=2*len(matrices), mismatch=mismatch)
        assert not mismatch, mismatch[:3]
        for n, force in run.order([(1, False), (256, False)] if args.smoke else CASES):
            run.tags.update(size=n, batch=1, op="awq_explicit" if force else "awq_default")
            print("start", run.tags, flush=True)
            inputs = [x[:, :129 if n == 1 else n] for x in batches]
            torch.cuda.reset_peak_memory_stats()
            measure(run, system, n, force, inputs)
            gc.collect()
            torch.cuda.empty_cache()
            print("complete", run.tags, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"awq")
    main(p.parse_args())
