"""A new deployment for every prefix of the actual #1112 call order."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import partial
import gc
import json
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import torch
import tvm_ffi

from experiments.pilot.common import compare, session, sync_time, telemetry
from experiments.pilot.group_norm import operators
from .aten import fingerprint
from .build import HERE, RESULTS
from .clean_code import sections, sha
from .driver_graph import launches
from .gn_prefix_plan import (BLOCKS, FIELDS, MODELS, ORIGINS, VERSIONS, deployments, fold,
                             requests, seed, sites)
from .gn_prefix_pools import groups
from .group import NEW, OLD, load_api, specialize
from .guard import reference
from .nms_runtime import wall
from .partitions import hashed
from .sites import (CODE, STUDIES, System, make_batch, model_info, package_versions, provenance,
                    vision_model)

FILES = CODE+[str(HERE/f) for f in (
    "GN_MEMORY.md", "gn_prefix_pools.py", "GN_PREFIX.md", "gn_prefix_plan.py", "gn_prefix.py", "gn_prefix_inputs.csv", "rollout_scores.csv",
    "rollout_design.py", "group.py", "clean_code.py", "driver_graph.py", "guard.py", "aten.py",
    "partitions.py", "nms_runtime.py", "guard_requests.csv", "rollout_batches.csv", "partitions.csv")]


def invoke(fn, is_git, **kw):
    if not is_git:
        return fn(**kw)
    kw["X"] = kw["X"].contiguous()
    y, _, mean, rstd, _ = fn(**kw)
    return y, mean, rstd


def adapter(key, fn):
    return partial(invoke, fn, not key.startswith("release_"))


class Inspect:
    """Use the call's actual shape, launch kwargs, tensor alignment and compiled program."""
    def __init__(self, fn):
        env = fn.__globals__.copy()
        tag = "_group_norm_forward_kernel"
        self.jit, self.meta = env[tag], None
        env[tag] = self
        self.call = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
        self.call.__kwdefaults__ = fn.__kwdefaults__

    def __getitem__(self, shape):
        def run(*a, **kw):
            compiled = self.jit[shape](*a, **kw)
            assert self.meta is None
            blob = compiled.asm["cubin"]
            chunks = [(name.decode(), len(code), sha(code)) for name,code in sections(blob)]
            assert chunks and all(size>0 for _,size,_ in chunks)
            self.meta = dict(grid=shape, tile=kw["BLOCK_SIZE"], warps=compiled.metadata.num_warps,
                             registers=compiled.n_regs, spills=compiled.n_spills,
                             shared=compiled.metadata.shared, cubin=sha(blob), sections=chunks,
                             executable=hashed([digest for _,_,digest in chunks]))
            return compiled
        return run


def metric(y, ref, classification):
    rec = compare(y, ref, 1e-4)
    if classification:
        rec.update(same_top1=int((y.argmax(-1)==ref.argmax(-1)).sum()),
                   predictions=y.argmax(-1).numel())
    rec["passed"] = bool(rec["finite"] and rec["strict"] and rec["rel_l2"] <= 1e-4
                         and rec.get("same_top1") == rec.get("predictions"))
    return rec


def local(run, system, raw):
    for idx, (x, mod) in enumerate(system.slots.values()):
        initial = fingerprint(x)
        gold = reference(x, mod)
        result, meta = {}, {}
        for key, fn in raw.items():
            if key == "divisor" and idx:
                continue
            obs = Inspect(fn)
            system.funcs["observed"] = adapter(key, obs.call)
            result[key] = system.primitive(mod, x, "observed")
            meta[key] = obs.meta
        system.funcs.pop("observed")
        assert initial == fingerprint(x)
        for key, output in result.items():
            original = "release_old" if key.startswith("release_") else "git_old"
            other = ("release_" if original=="git_old" else "git_")+("old" if key.endswith("_old") else "new")
            tests = {"parent":result[original], "fp64":gold, "cross":result[other]}
            if key in ("constants", "divisor"):
                tests["merged"] = result["git_new"]
            scores = {k:[metric(a,b,False) for a,b in zip(output,v,strict=True)] for k,v in tests.items()}
            run.write("local", index=idx, activation=initial, arm=key, launch=meta[key], tests=scores)
        del result, meta, gold, tests, output


def graph_record(g, nodes, stock):
    logged = launches(g)
    gn, other = [], []
    for v in logged:
        (gn if "group_norm_forward_kernel" in v.get("kernel","") else other).append(v)
    grids = sorted(v["grid"] for v in gn)
    expected = [[v["shape"][0],v["groups"],1] for v in nodes for _ in v["sites"]]
    assert grids == ([] if stock else sorted(expected))
    # Compact, lossless multiplicities for the target, and a stable digest for all other nodes.
    def counts(items):
        return dict(sorted(Counter(json.dumps(v,sort_keys=True,separators=(",",":")) for v in items).items()))
    return dict(gn=len(gn), total=len(logged), target=counts(gn), other=hashed(counts(other)),
                kinds=dict(Counter(str(v["kind"]) for v in logged)))


def capture(run, system, x, plans):
    result = {}
    for name in run.order(plans):
        fn = partial(system.forward, x, plans[name])
        start = sync_time()
        for _ in range(2):
            fn()
        warmed = sync_time()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        y = fn()
        g.capture_end()
        g.instantiate()
        info = graph_record(g, system.nodes, name=="stock")
        g.replay()
        end = sync_time()
        result[name] = g.replay, y
        run.write("setup", phase="graph", arm=name, warm_s=warmed-start, capture_s=end-warmed, **info)
    return result


def direct(system, x, plans, stack):
    """One binding per module. Only change a plan reference outside eager calls."""
    original = {s:m.forward for s,m in system.names.items()}
    active = None
    def select(name):
        nonlocal active
        active = plans[name]
    def dispatch(s, inp):
        if active == "stock":
            return original[s](inp)
        return system.operation(system.names[s], inp, active[s])
    for s,m in system.names.items():
        stack.enter_context(patch.object(m, "forward", partial(dispatch, s)))
    call = partial(system.base, x)
    return call, select


def validation(run, graphs, call, select, eager, when, classification):
    if when == "before":
        for fn, _ in graphs.values():
            fn()
    captured = {a:y for a,(_,y) in graphs.items()}
    uncaptured = {}
    for a in graphs:
        select(a)
        uncaptured[a] = call()
    for mode, group, names in (("graph",captured,graphs), ("eager",uncaptured,eager)):
        for a in names:
            origin, _, label = a.partition("_")
            parent = origin+"_old" if a!="stock" else "stock"
            tests = dict(parent=group[parent], stock=group["stock"])
            if mode == "graph":
                tests["direct"] = uncaptured[a]
            if a!="stock":
                other = (ORIGINS[1-ORIGINS.index(origin)]+"_"+label)
                if other in names:
                    tests["cross"] = group[other]
            scores = {k:metric(group[a],ref,classification) for k,ref in tests.items()}
            run.write("check", phase=mode, when=when, arm=a, output=fingerprint(group[a]), tests=scores)
    return {k:fingerprint(y) for k,y in captured.items()}


def measure(run, net, key, source, r, smoke):
    model, size, b = key
    req = requests()[key,r,smoke]
    batches = make_batch(run, model, net, fold(r, smoke), len(req), b, size)
    torch.cuda.reset_peak_memory_stats()
    x = batches[0].cuda()
    system = System("gn", model, net, {k:adapter(k,f) for k,f in source.items()})
    start = sync_time()
    system.forward(x, dict.fromkeys(system.names, "git_old"), collect=True)
    order = [s for s,_ in system.order]
    fixed = sites()[key]
    assert order == [row["name"] for row in fixed]
    assert all(hashed(system.nodes[v["signature"]]) == v["node"] for v in fixed)
    span = system.nodes[0]["shape"][-1]*system.nodes[0]["shape"][-2]
    raw = dict(source, divisor=specialize("divisor", span))
    system.funcs["divisor"] = adapter("divisor", raw["divisor"])
    plans, eager = (deployments(order,p) for p in BLOCKS)
    run.write("trace", order=order, signatures=system.nodes, plan=hashed(plans), eager=hashed(eager),
              span=span, collect_s=sync_time()-start)
    local(run, system, raw)
    panels = groups(key, plans, eager)
    for i in run.order(panels):
        run.tags.update(panel=i)
        x.copy_(batches[0])
        bench_panel(run, system, x, panels[i], eager if i==0 else {},
                    smoke, model, size, b, batches, req, start)
        run.tags.pop("panel")
        gc.collect()
        torch.cuda.empty_cache()
    run.write("complete", peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
              hw=telemetry())


def bench_panel(run, system, x, plans, eager, smoke, model, size, b, batches, req, start):
    graphs = capture(run, system, x, plans)
    replays = {a:g[0] for a,g in graphs.items()}
    with ExitStack() as stack:
        call, select = direct(system, x, plans, stack)
        for j, (batch, row) in enumerate(zip(batches, req, strict=True)):
            x.copy_(batch)
            run.tags.update(request=j)
            image = fingerprint(batch)
            modes = run.order(BLOCKS) if eager else ["graph"]
            run.write("input", sha=image, sources=row["sources"], content=row["content"], modes=modes)
            before = validation(run, graphs, call, select, eager, "before", model!="unet")
            for mode in modes:
                blocks = 3 if smoke else BLOCKS[mode]
                if mode == "graph":
                    run.bench(replays, mode, blocks=blocks, warm=2)
                else:
                    wall(run, dict.fromkeys(eager, call), mode, blocks, 2, prepare=select)
            after = validation(run, graphs, call, select, eager, "after", model!="unet")
            assert image == fingerprint(x)
            run.write("replayed", differences=sorted(k for k in before if before[k]!=after[k]))
            run.tags.pop("request")
            print("Request", model, size, b, j, round(sync_time()-start,2), flush=True)
    graphs.clear()


@torch.inference_mode()
def main(args):
    m, r, smoke = args.model, args.run, args.smoke
    fold(r, smoke)
    assert (OLD, NEW) == VERSIONS
    assert sorted(STUDIES["gn",m]) == sorted((s,b) for k,s,b in sites() if k==m)
    with session(args.out/f"{m}-{r}.jsonl.gz", seed(m,r), FILES) as run, tvm_ffi.use_torch_stream():
        net = vision_model(m).cuda()
        git, _, hashes = load_api()
        release = operators()
        funcs = dict(git_old=git["old"], git_new=git["new"], release_old=release["source"],
                     release_new=release["target"], constants=specialize("both"))
        assert not net.training
        run.tags = dict(model=m, pr=1112, run=r)
        run.write("configuration", metadata=model_info(m), packages=package_versions(), hashes=hashes,
                  versions=VERSIONS, release=provenance("gn"), smoke=smoke)
        for size,b in run.order(STUDIES["gn",m]):
            run.tags.update(size=size,batch=b)
            print("Begin", run.tags, flush=True)
            measure(run, net, tuple(run.tags[k] for k in FIELDS), funcs, r, smoke)
            gc.collect()
            torch.cuda.empty_cache()
        print("Complete", m, r, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--out", type=Path, default=RESULTS/"gn_prefix")
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
