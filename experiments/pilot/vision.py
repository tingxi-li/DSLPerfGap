"""Measure the two versions of a GroupNorm loop in a pretrained ResNet-50."""
import argparse
from contextlib import ExitStack
import gc
import importlib.metadata
from pathlib import Path
from unittest.mock import patch

import torch

from .assets import ensure_swe, REV
from .common import RESULTS, session, sync_time, compare
from .group_norm import operators, ENTRY
from .vision_assets import (classifier, indices, requests, MODEL_REV, CORPUS_REV,
                            MODEL_HASH, CORPUS_HASH)

LIMIT = 8192


def choice(ops, site, arm, x):
    span = x[0].numel() // site.num_groups
    if arm == "guard":
        version = "target" if span <= LIMIT else "source"
    else:
        version = "target" if arm.endswith("_new") else "source"
    return ops[version](X=x, W=site.weight, B=site.bias, num_channels=site.num_channels,
                        num_groups=site.num_groups, eps=site.eps)[0]


def apply(ops, net, sites, arm, x, phase):
    if phase == "op":
        return net.bn1(x) if arm == "stock" else choice(ops, net.bn1, arm, x)
    if arm == "stock":
        replace = ()
    else:
        replace = (net.bn1,) if arm.startswith("one") else sites
    with ExitStack() as stack:
        for layer in replace:
            def norm(tensor, module=layer):
                return choice(ops, module, arm, tensor)
            stack.enter_context(patch.object(layer, "forward", norm))
        if phase == "stem":
            return net.maxpool(net.act1(net.bn1(net.conv1(x))))
        return net(x)


def inspect(net, x, sites):
    records = []

    def hook(name):
        def describe(module, args):
            t, = args
            assert t.is_contiguous() and t.dtype == torch.float32
            span = t[0].numel() // module.num_groups
            records.append(dict(name=name, shape=list(t.shape), groups=module.num_groups,
                                eps=module.eps, elements=span, dispatch="target" if span <= LIMIT else "source"))
        return describe

    handles = [m.register_forward_pre_hook(hook(name)) for name, m in net.named_modules() if m in sites]
    try:
        net(x)
    finally:
        for handler in handles:
            handler.remove()
    assert len(records) == len(sites) == 53 and records[0]["name"] == "bn1"
    return records


def evaluate(run, graphs, phase, request):
    for replay, _ in graphs.values():
        replay()
    stock = graphs["stock"][1]
    for name, (_, y) in graphs.items():
        baseline = "stock" if name == "stock" else "one" if name.startswith("one") else "all"
        ref = graphs[baseline][1]
        check = compare(y, stock)
        equivalent = torch.equal(y, ref)
        same_class = None
        if phase == "full":
            same_class = int((y.argmax(1) == stock.argmax(1)).sum())
        passed = equivalent and check["finite"] and check["rel_l2"] <= .002
        run.write("check", phase=phase, arm=name, request=request, passed=passed,
                  reference=baseline, pair_exact=equivalent, same_class=same_class, **check)
    funcs = {name: g[0] for name, g in graphs.items()}
    for prep in (run.order(["repeat", "evict"]) if phase in ("real", "random") else [None]):
        run.bench(funcs, phase, blocks=9 if phase == "full" else 21, prep=prep, request=request)


def measure(run, net, sites, ops, batches, ids, b, pixels):
    run.tags = dict(batch=b, pixels=pixels)
    x = batches[0][:b].cuda()
    first = net.conv1(x)
    run.write("geometry", sites=inspect(net, x, sites))
    graphs = {}
    for phase in ("op", "stem", "full"):
        inputs = first if phase == "op" else x
        arms = ["stock", "one", "one_aa", "one_new"]
        if phase == "full":
            arms += ["all", "all_aa", "all_new", "guard"]
        jobs = {k: lambda k=k: apply(ops, net, sites, k, inputs, phase) for k in arms}
        graphs[phase] = run.capture(jobs, phase)
    for batch, names in zip(batches, ids, strict=True):
        x.copy_(batch[:b])
        request = names[0]
        for phase in run.order(["random", "real"]):
            if phase == "real":
                start = sync_time()
                first.copy_(net.conv1(x))
                run.write("collect", request=request, wall_s=sync_time()-start)
            else:
                first.normal_()
            evaluate(run, graphs["op"], phase, request)
        evaluate(run, graphs["stem"], "stem", request)
        evaluate(run, graphs["full"], "full", request)
    run.write("end_case", peak=torch.cuda.max_memory_allocated())
    print(pixels, b, len(batches), "batches", flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    net = classifier()
    ids = indices(args.run, args.smoke)
    images = {k: requests(net, ids, k) for k in (224, 288)}
    ops = operators()
    files = ["vision.py", "vision_assets.py", "group_norm.py", "GROUPNORM.md"]
    with session(args.out / f"vision{args.run}.jsonl.gz", 99170+args.run, files) as run:
        net = net.cuda()
        sites = [m for m in net.modules() if isinstance(m, torch.nn.GroupNorm)]
        packages = {k: importlib.metadata.version(k) for k in ("timm", "torchvision", "pillow", "pyarrow")}
        run.write("images", external=REV, entry=ENTRY, smoke=args.smoke, ids=ids, limit=LIMIT,
                  revision=MODEL_REV, weights=MODEL_HASH, corpus=CORPUS_REV, parquet=CORPUS_HASH,
                  packages=packages, preprocessing={k: images[k][0] for k in images})
        cases = [(px, b) for px in images for b in (1, 16)]
        for px, b in ([(224, 1)] if args.smoke else cases if args.run == 0 else reversed(cases)):
            measure(run, net, sites, ops, images[px][1], ids, b, px)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
