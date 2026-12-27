"""Trace real call sites and benchmark replacements in a common all-old context."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import importlib.metadata
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
import tvm_ffi

from experiments.pilot.assets import DATA, REV, CORPUS, HASHES, digest
from experiments.pilot.common import compare, session, sync_time, telemetry, load_py
from experiments.pilot.group_norm import operators, WHERE, specialized
from experiments.pilot.vision_assets import CORPUS_REV, CORPUS_HASH
from .build import CACHE, HERE, RESULTS, setup, ENTRIES, entries
from .fi_build import records, load
from .site_assets import image_indices, images, language_model, model_info, text_rows, vision_model
from .stats import pair

# Pixels or text tokens, batch. The UNet takes an independent latent noise sample.
STUDIES = {
    ("gn", "resnet"): [(224, 1), (224, 16), (288, 1), (288, 16)],
    ("gn", "bit"): [(448, 1), (448, 4)],
    ("gn", "unet"): [(32, 1), (32, 16)],
    ("int8", "convnext"): [(224, 1), (224, 16)],
    ("int8", "swin"): [(224, 1), (224, 16)],
    ("int8", "pythia"): [(128, 1), (1024, 4), (2048, 2)],
    ("ln", "convnext"): [(224, 1), (224, 16)],
    ("ln", "swin"): [(224, 1), (224, 16)],
}
SIZES = dict(resnet=53, bit=49, unet=51, pythia=48)
PR = dict(gn=1112, int8=20331, ln=8935)
FILES = ("SITES.md", "sites.py", "site_assets.py", "models.py", "resources.csv",
         "fi_build.py", "dispatch.csv", "build.py", "locked.sh")
CODE = [str(HERE/name) for name in FILES] + ["group_norm.py", "vision_assets.py"]


def package_versions():
    return {k: importlib.metadata.version(k) for k in
            ("torchvision", "pyarrow", "timm", "safetensors", "diffusers", "pillow", "apache-tvm-ffi")}


def op_functions(op):
    if op == "gn":
        funcs = operators()
        folder = CACHE / "gn_special"
        folder.mkdir(parents=True, exist_ok=True)
        return dict(old=funcs["source"], new=funcs["target"], specialized=specialized(folder))
    if op == "ln":
        return {k: load(8935, s) for k, s in (("old", "before"), ("new", "after"))}
    if op != "int8":
        raise KeyError(op)
    setup(116)
    root = ENTRIES/entries()[116]
    return dict(old=load_py("scale_old", root/"source.py").source_impl,
                new=load_py("scale_new", root/"target.py").optimized_impl)


def provenance(op):
    if op == "ln":
        return dict(git=records()[8935])
    directory = WHERE if op == "gn" else ENTRIES / entries()[116]
    return dict(task_root=REV, files={p.name: digest(p) for p in directory.glob("*.py")})


def chosen(op, name, m):
    if op == "gn":
        return isinstance(m, nn.GroupNorm)
    if op == "ln":
        return isinstance(m, nn.LayerNorm) and type(m).__name__ == "LayerNorm"
    return isinstance(m, nn.Linear) and name.endswith((".mlp.fc1", ".mlp.fc2",
                                                        ".mlp.dense_h_to_4h", ".mlp.dense_4h_to_h"))


def quant_weight(m):
    w = m.weight.float()
    scale = w.abs().amax(-1).clamp_min(1e-20)/127
    w8 = torch.round(w/scale[:, None]).clamp(-127, 127).to(torch.int8)
    return w8.T, scale


def linear_int8(x, xq, scale, weight, bias):
    w8, ws = weight
    t = xq.view(-1, x.size(-1))
    n = t.size(0)
    extra = max((-n) % 8, 32-n)
    if extra:
        t = F.pad(t, (0, 0, 0, extra))
    y = torch._int_mm(t, w8)[:n]
    out = y.float() * scale * ws
    if bias is not None:
        out = out + bias
    return out.view(*x.shape[:-1], w8.shape[1])


def geometry(op, mod, x):
    d = x.shape[-1]
    eps = getattr(mod, "eps", None)
    groups = getattr(mod, "num_groups", None)
    width = x[0].numel()//groups if op == "gn" else d
    return (tuple(x.shape), tuple(x.stride()), str(x.dtype), groups, eps, width)


def opcheck(output, reference):
    def pack(v):
        return v if isinstance(v, (tuple, list)) else (v,)
    metrics = []
    for y, ref in zip(pack(output), pack(reference), strict=True):
        if y is None and ref is None:
            continue
        assert y.shape == ref.shape and y.dtype == ref.dtype
        if y.is_floating_point():
            metrics.append(compare(y, ref, 1e-4))
        else:
            good = torch.equal(y, ref)
            metrics.append({"finite": True, "strict": good, "exact": good})
    return dict(outputs=metrics, passed=all(c["strict"] for c in metrics),
                exact=all(c["exact"] for c in metrics))


def modelcheck(y, old, stock, classification=True):
    result = compare(y, old, 1e-4)
    anchor = compare(y, stock, 1e-4)
    if classification:
        pick = y.argmax(-1)
        result["same_top1"] = int((pick == old.argmax(-1)).sum())
        anchor["same_top1"] = int((pick == stock.argmax(-1)).sum())
        result["predictions"] = pick.numel()
    return dict(pair=result, stock=anchor, passed=bool(result["strict"] and (not classification or
                    result["same_top1"] == result["predictions"])))


class System:
    def __init__(self, op, model, net, funcs):
        self.op, self.model, self.net, self.funcs = op, model, net, funcs
        self.names = {n: m for n, m in net.named_modules() if chosen(op, n, m)}
        count = SIZES.get(model, (72 if model == "convnext" else 48)
                          if op == "int8" else (36 if model == "convnext" else 53))
        assert len(self.names) == count, (len(self.names), count)
        self.weights = {}
        if op == "int8":
            self.weights = {m: quant_weight(m) for m in self.names.values()}
        if op == "ln":
            # Preserve stock BF16 parameters. Supply the same affine values
            # as FP32 to both FlashInfer interfaces outside the graph.
            self.weights = {m: (m.weight.float(), m.bias.float()) for m in self.names.values()}
        self.step = torch.tensor([999], device="cuda")
        self.slots, self.order, self.nodes = {}, [], []

    def base(self, data):
        if self.model == "pythia":
            return self.net(input_ids=data, use_cache=False, logits_to_keep=1).logits
        if self.model == "unet":
            return self.net(data, self.step, return_dict=False)[0]
        return self.net(data)

    def primitive(self, module, x, arm):
        fn = self.funcs[arm]
        if self.op == "gn":
            return fn(X=x, W=module.weight, B=module.bias, num_groups=module.num_groups,
                      num_channels=module.num_channels, eps=module.eps)
        y = x.contiguous().view(-1, x.size(-1))
        if self.op == "ln":
            weight, bias = self.weights[module]
            assert x.dtype == torch.bfloat16 and weight.dtype == bias.dtype == torch.float32
            out = torch.empty_like(y)
            fn(out, y, weight, bias, module.eps)
            return out.view(x.shape)
        assert x.dtype == torch.float32
        return fn(input=y, symmetric=True)

    def operation(self, m, x, arm):
        a = self.primitive(m, x, arm)
        if self.op == "gn":
            y = a[0]
            if self.model == "bit":
                y = m.act(m.drop(y))
            return y
        if self.op == "ln":
            return a
        return linear_int8(x, a[0], a[1], self.weights[m], m.bias)

    def forward(self, data, plan, collect=False):
        records, seen = [], set()
        if plan == "stock":
            return self.base(data)

        def call(name, x):
            m = self.names[name]
            if collect:
                geo = geometry(self.op, m, x)
                if geo not in seen:
                    if geo not in self.slots:
                        slot = torch.empty_strided(x.size(), x.stride(), dtype=x.dtype, device=x.device)
                        self.slots[geo] = slot, m
                    self.slots[geo][0].copy_(x)
                    seen.add(geo)
                records.append((name, geo))
            return self.operation(m, x, plan.get(name, "old"))

        with ExitStack() as stack:
            for name, mod in self.names.items():
                stack.enter_context(patch.object(mod, "forward", lambda x, name=name: call(name, x)))
            out = self.base(data)
        if collect:
            if not self.order:
                self.order = records
                assert len(records) == len(self.names) and set(n for n, _ in records) == set(self.names)
                freq = Counter(g for _, g in records)
                keys = list(self.slots)
                for k, geo in enumerate(keys):
                    shape, stride, dtype, groups, eps, width = geo
                    self.nodes.append(dict(index=k, shape=shape, stride=stride, dtype=dtype,
                         groups=groups, eps=eps, width=width, size=math.prod(shape),
                         count=freq[geo], sites=[n for n, g in records if g == geo]))
            else:
                assert self.order == records
        return out

    def plans(self):
        n = len(self.order)
        def first(k):
            return {name: "new" for name, _ in self.order[:k]}
        plans = dict(stock="stock", old={}, aa={}, first=first(1), quarter=first(math.ceil(n/4)),
                     half=first(math.ceil(n/2)), last={self.order[-1][0]: "new"}, all=first(n))
        if self.op == "gn":
            plans["guard"] = {name: "new" for name, geo in self.order if geo[-1] <= 8192}
            plans["specialized"] = {name: "specialized" for name, _ in self.order}
        return plans


def make_batch(run, model, net, fold, count, b, size):
    if model == "pythia":
        ids, batches = text_rows(model, fold, count, b, size, stride=24)
        run.write("requests", corpus=CORPUS, sha=HASHES["data.zip"], document_ids=ids)
    elif model == "unet":
        seeds = [302141 + fold*1000+b*10+j for j in range(count)]
        batches = [torch.randn((b, 3, size, size), generator=torch.Generator().manual_seed(s))
                   for s in seeds]
        run.write("requests", timestep=999, seeds=seeds)
    else:
        ids = image_indices(fold, count, b)
        config, batches = images(net, ids, size)
        run.write("requests", config=config, image_ids=ids, corpus=CORPUS_REV, sha=CORPUS_HASH)
    return batches


def measure_signature(run, system, idx, req, graphs):
    captured = graphs["op", idx]
    calls = {k: val[0] for k, val in captured.items()}
    for fn in calls.values():
        fn()
    for arm in calls:
        run.write("check", request=req, phase="op", arm=arm, index=idx,
                  **opcheck(captured[arm][1], captured["old"][1]))
    for prep in run.order(["repeat", "evict"]):
        run.bench(calls, "op", prep=prep, blocks=31, request=req, index=idx)
    if ("module", idx) in graphs:
        block = graphs["module", idx]
        for fn, _ in block.values():
            fn()
        run.write("check", request=req, phase="module", arm="new", index=idx,
                  **opcheck(block["new"][1], block["old"][1]))
        run.bench({k: v[0] for k, v in block.items()}, "module", blocks=15,
                  request=req, index=idx, prep="evict")


def measure(run, system, batches):
    x = batches[0].cuda()
    t0 = sync_time()
    system.forward(x, {}, collect=True)
    plans = system.plans()
    nodes = system.nodes
    run.write("trace", plan=plans, n=len(system.order), unique=len(nodes), signatures=nodes,
              order=[name for name, _ in system.order], collect_s=sync_time()-t0)
    graphs = {}
    for idx, (slot, m) in enumerate(system.slots.values()):
        run.tags.update(index=idx)
        arms = ["old", "new", "aa"]
        def fn(arm):
            return system.primitive(m, slot, "old" if arm == "aa" else arm)
        graphs["op", idx] = run.capture({a: lambda a=a: fn(a) for a in arms}, "op")
        if system.op == "int8":
            graphs["module", idx] = run.capture({
                a: lambda a=a: system.operation(m, slot, a) for a in ("old", "new")}, "module")
        del run.tags["index"]
    full = run.capture({a: lambda arm=a: system.forward(x, plans[arm]) for a in plans}, "full")
    for req, batch in enumerate(batches):
        x.copy_(batch)
        t0 = sync_time()
        eager = system.forward(x, {}, collect=True)
        run.write("refresh", request=req, seconds=sync_time()-t0)
        for idx in run.order(range(len(nodes))):
            measure_signature(run, system, idx, req, graphs)
        for fn, _ in full.values():
            fn()
        baseline = full["old"][1]
        for arm, (_, y) in {**full, "eager": (None, eager)}.items():
            run.write("check", phase="full", request=req, arm=arm,
                      **modelcheck(y, baseline, full["stock"][1], system.model != "unet"))
        run.bench({k: v[0] for k, v in full.items()}, "full", request=req, blocks=11)
    run.write("complete", peak=torch.cuda.max_memory_allocated(), hw=telemetry())


@torch.inference_mode()
def main(args):
    key = args.op, args.model
    i = list(STUDIES).index(key)
    seed = 500716 + 5000*args.run + 100*i
    filename = args.out/f"{args.op}-{args.model}-{args.run}.jsonl.gz"
    with session(filename, seed, CODE) as run, tvm_ffi.use_torch_stream():
        funcs = op_functions(args.op)
        if args.model == "pythia":
            net = language_model(args.model, torch.float32).cuda()
        else:
            net = vision_model(args.model).cuda()
        if args.model in ("convnext", "swin"):
            net = net.to(memory_format=torch.channels_last)
        if args.op == "ln":
            net = net.bfloat16()
        run.tags = dict(op=args.op, model=args.model, pr=PR[args.op], run=args.run)
        run.write("configuration", metadata=model_info(args.model), packages=package_versions(),
                  implementation=provenance(args.op), smoke=args.smoke)
        for pixels, b in run.order(STUDIES[key]):
            if args.smoke and (pixels, b) != STUDIES[key][0]:
                continue
            run.tags.update(size=pixels, batch=b)
            batches = make_batch(run, args.model, net, args.run, 1 if args.smoke else 6, b, pixels)
            if args.op == "ln":
                batches = [x.bfloat16() for x in batches]
            if args.model in ("convnext", "swin"):
                batches = [x.contiguous(memory_format=torch.channels_last) for x in batches]
            torch.cuda.reset_peak_memory_stats()
            print("start", run.tags, flush=True)
            measure(run, System(args.op, args.model, net, funcs), batches)
            print("complete", run.tags, flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--op", choices=PR, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"sites")
    main(p.parse_args())
