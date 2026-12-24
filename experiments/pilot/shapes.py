"""Can shape specialization and a measured dispatch table help a real caller?"""
import argparse
from contextlib import ExitStack
import gc
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from .assets import REV, ensure_swe
from .common import RESULTS, compare, session, sync_time
from .group_norm import ENTRY, operators, specialized, instrument
from .shape_assets import ARMS, CASES, METHODS, batches, inputs, method
from .vision import inspect
from .vision_assets import classifier, MODEL_HASH, CORPUS_HASH


def norm(operation, layer, x):
    return operation(X=x, W=layer.weight, B=layer.bias, num_channels=layer.num_channels,
                     num_groups=layer.num_groups, eps=layer.eps)


def select(run, ops, net, x, sites):
    start = sync_time()
    description = inspect(net, x, sites)
    groups = {}
    for i, site in enumerate(description):
        key = tuple(site["shape"]), site["groups"], site["eps"]
        if key not in groups:
            groups[key] = dict(**site, index=i, names=[])
        groups[key]["names"].append(site["name"])
    assert len(groups) == 12
    assert len(next(iter(groups.values()))["names"]) == 1
    collection = sync_time()-start
    for group in groups.values():
        t = torch.randn(*group["shape"], device="cuda")
        layer = net.get_submodule(group["name"])
        run.tags["index"] = group["index"]
        funcs = {a: lambda a=a, layer=layer, t=t: norm(ops[a], layer, t) for a in METHODS}
        graphs = run.capture(funcs, "shape")
        ref = graphs["source"][1]
        group["exact"] = {}
        for arm, (_, out) in graphs.items():
            checks = [compare(y, r) for y, r in zip(out, ref, strict=True)]
            group["exact"][arm] = all(c["exact"] for c in checks)
            run.write("operator", arm=arm, checks=checks)
        jobs = {k: v[0] for k, v in graphs.items()}
        for prep in run.order(["repeat", "evict"]):
            samples = run.bench(jobs, "shape", blocks=21, prep=prep)
            group[prep] = {k: median(v) for k, v in samples.items()}
        choose = group["exact"]["target"] and group["evict"]["source"] >= 1.10*group["evict"]["target"]
        group["winner"] = "target" if choose else "source"
        del run.tags["index"]
    groups = list(groups.values())
    run.write("decision", groups=groups, capture_inputs_s=collection, selection_s=sync_time()-start)
    return groups


def forward(net, ops, groups, arm, x):
    with ExitStack() as stack:
        for group in groups:
            selected = method(arm, group)
            if selected != "stock":
                for name in group["names"]:
                    layer = net.get_submodule(name)

                    def compute(inp, m=layer, op=ops[selected]):
                        return norm(op, m, inp)[0]
                    stack.enter_context(patch.object(layer, "forward", compute))
        return net(x)


def measure(run, net, sites, ops, images, ids, px, b):
    run.tags = dict(pixels=px, batch=b)
    x = images[0][:b].cuda()
    groups = select(run, ops, net, x, sites)
    exact = {arm: all(g["exact"].get(method(arm, g), True) for g in groups) for arm in ARMS}
    graphs = run.capture({a: lambda a=a: forward(net, ops, groups, a, x) for a in ARMS}, "full")
    for names, batch in zip(ids[1:], images[1:], strict=True):
        x.copy_(batch[:b])
        for replay, _ in graphs.values():
            replay()
        stock = graphs["stock"][1]
        for name, (_, out) in graphs.items():
            ref = "stock" if name == "stock" else "one" if name.startswith("one") else "all"
            check = compare(out, stock)
            matches = torch.equal(out, graphs[ref][1])
            same = int((out.argmax(1) == stock.argmax(1)).sum())
            numeric = check["finite"] and check["rel_l2"] <= .002
            run.write("check", arm=name, request=names[0], reference=ref, numeric=numeric,
                      local_exact=exact[name], pair_exact=matches, same_class=same,
                      passed=numeric and matches and exact[name], **check)
        run.bench({a: k[0] for a, k in graphs.items()}, "full", blocks=9, request=names[0])
    run.write("end_case", peak=torch.cuda.max_memory_allocated())
    print(px, b, len(ids)-1, "batches", flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    net = classifier()
    ids = batches(args.run, args.smoke)
    images = {px: inputs(net, ids, px) for px in (224, 256, 288)}
    ops = operators()
    files = ["shapes.py", "shape_assets.py", "group_norm.py", "vision_assets.py", "vision.py", "SHAPES.md"]
    with TemporaryDirectory() as directory, session(
            args.out / f"shapes{args.run}.jsonl.gz", 172766+args.run, files) as run:
        ops["static"] = specialized(directory)
        ops["cap"] = instrument(ops["target"], cap=8192)[0]
        net = net.cuda()
        sites = [m for m in net.modules() if isinstance(m, torch.nn.GroupNorm)]
        run.write("images", external=REV, entry=ENTRY, smoke=args.smoke, ids=ids,
                  weights=MODEL_HASH, parquet=CORPUS_HASH, preprocessing={k: v[0] for k, v in images.items()})
        for px, b in ([(256, 4)] if args.smoke else CASES if args.run == 0 else reversed(CASES)):
            measure(run, net, sites, ops, images[px][1], ids, px, b)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
