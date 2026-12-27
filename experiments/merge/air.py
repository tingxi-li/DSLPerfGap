"""Git-level replay and controlled launch geometry for FlashInfer #2752."""
import argparse
import ast
import gc
import hashlib
import itertools
import math
from pathlib import Path
from typing import Any, List, Optional, Tuple
import warnings

import numpy as np
import torch
import tvm_ffi

from experiments.pilot.common import compare, session, sync_time, telemetry
from .air_build import Air, VERSIONS, MERGE, git
from .build import HERE, RESULTS
from .design import read

FILES = ("AIR.md", "air_build.py", "air.py", "fi_build.py", "locked.sh", "workloads.csv",
         "merges.csv")
BATCHES = (1, 16, 64, 96, 99, 108, 109, 128)
VOCABS = (32000, 128256, 152064)
THRESHOLDS = (.5, .8, 1.)
DISTRIBUTIONS = ("uniform", "normal")


def bridge_rows():
    import json
    rows = [r for r in read(HERE/"workloads.csv") if r["id"] == "41"]
    for r in rows:
        params = json.loads(r["params"])
        yield (int(r["index"]), int(r["documented"]), params["batch_size"],
               params["vocab_size"], params["top_p"])


def merged_timer():
    code = git("show", f"{MERGE}:flashinfer/testing/utils.py")
    names = {"bench_gpu_time", "bench_gpu_time_with_cuda_event", "_extract_gpu_tensors",
             "_infer_device_from_tensors", "get_l2_cache_size"}
    tree = ast.parse(code)
    tree.body = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    assert len(tree.body) == len(names)
    ns = dict(torch=torch, np=np, warnings=warnings, Tuple=Tuple, Any=Any, List=List, Optional=Optional)
    exec(compile(tree, "merged_flashinfer_testing_utils.py", "exec"), ns)
    return ns["bench_gpu_time"], hashlib.sha256(code.encode()).hexdigest()


def probabilities(b, v, distribution, seed):
    torch.manual_seed(seed)
    if distribution == "uniform":
        x = torch.rand(b, v, device="cuda")
        return x/x.sum(-1, keepdim=True)
    assert distribution == "normal"
    return torch.randn(b, v, device="cuda").softmax(-1)


def oracle(x, p):
    if p == 1:
        return x/x.sum(-1, keepdim=True)
    probs = x.sort(-1, descending=True).values
    rank = (probs.cumsum(-1) < p).sum(-1, keepdim=True).clamp_max(x.size(-1)-1)
    picked = x * (x >= probs.gather(1, rank))
    return picked/picked.sum(-1, keepdim=True)


def fidelity(x, ref):
    out = compare(x, ref, tol=1e-4)
    if not out["finite"]:
        return {**out, "passed": False}
    tv = (x-ref).abs().sum(-1)/2
    mass = (x.sum(-1)-1).abs().max().item()
    good = (x >= 0).all().item()
    match = (x.argmax(-1) == ref.argmax(-1))
    return dict(**out, passed=bool(out["strict"] and good and mass <= .0001),
                tv_mean=tv.mean().item(), tv_max=tv.max().item(),
                mass_error=mass, same_top1=int(match.sum().item()),
                support_xor=int(((x > 0) != (ref > 0)).sum().item()))


def evaluate(run, outputs, x, p, phase, request=None):
    gold = oracle(x, p)
    for k, v in outputs.items():
        run.write("check", phase=phase, request=request, arm=k,
                  pair=fidelity(v, outputs["old"]), reference=fidelity(v, gold),
                  kept=float((v > 0).sum(-1).float().mean()))


def jobs(air, x, p, arms):
    buffers = {}
    for k in arms:
        out = torch.full_like(x, -1)
        ws = None if k in ("aa", "old") else torch.empty(Air.size(*x.shape), dtype=torch.uint8,
                                                         device=x.device)
        buffers[k] = lambda k=k, y=out, w=ws: air.apply(k, x, p, y, w)
    return buffers


def capture(run, air, x, p, arms=("old", "new", "aa"), phase="graph"):
    # Retain the closures holding preallocated workspace for graph lifetime.
    calls = jobs(air, x, p, arms)
    graphs = run.capture(calls, phase)
    for replay, _ in graphs.values():
        replay()
    sync_time()
    evaluate(run, {k: g[1] for k, g in graphs.items()}, x, p, phase)
    run.bench({k: g[0] for k, g in graphs.items()}, phase, blocks=31, prep="evict")
    del graphs, calls


def bridge(run, air, r, seed, smoke):
    timer, sha = merged_timer()
    run.write("timer", sha=sha, dry_ms=100, measure_ms=1000, smoke=smoke)
    cases = list(itertools.product(bridge_rows(), DISTRIBUTIONS))
    if smoke:
        cases = [c for c in cases if c[0][0] in (0, 7, 9)]
    for (idx, doc, b, v, p), dist in run.order(cases):
        key = seed + idx*10 + int(dist == "normal")
        x = probabilities(b, v, dist, key)
        run.tags.update(index=idx, documented=doc, b=b, v=v, p=p, distribution=dist,
                        seed_case=key, blocks_row=air.blocks(b, v))
        print("bridge", r, idx, b, v, p, dist, flush=True)
        order = run.order(["old", "new"])
        samples = {}
        outputs = {}
        for k in order:
            fn = lambda k=k: air.apply(k, x, p)
            outputs[k] = fn()
            values = timer(fn, dry_run_time_ms=10 if smoke else 100,
                           repeat_time_ms=50 if smoke else 1000)
            samples[k] = [round(float(t)*1e3, 6) for t in values]
        evaluate(run, outputs, x, p, "pr_timer")
        run.write("time", phase="pr_timer", samples=samples, order=order, hw=telemetry())
        capture(run, air, x, p)
        del x, outputs
        gc.collect()
        torch.cuda.empty_cache()


def controls(run, air, r, seed, smoke):
    cells = list(itertools.product(BATCHES, VOCABS, DISTRIBUTIONS))
    if smoke:
        cells = [(99, 32000, "normal"), (1, 152064, "uniform")]
    for b, v, dist in run.order(cells):
        key = seed + BATCHES.index(b)*100 + VOCABS.index(v)*10 + int(dist == "normal")
        x = probabilities(b, v, dist, key)
        blocks = air.blocks(b, v)
        run.tags.update(b=b, v=v, distribution=dist, seed_case=key, blocks_row=blocks)
        print("factorial", r, b, v, dist, blocks, flush=True)
        for p in run.order(THRESHOLDS):
            run.tags.update(p=p)
            arms = ["old", "new", "aa"]
            if b in (1, 99, 128) and v in (32000, 152064) and p != 1:
                arms.extend("force"+str(i) for i in (0, 1, 2, 4, 8, 16))
            capture(run, air, x, p, arms)
        del x
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main(args):
    seed = 1930007 + args.run*50000 + 5000*int(args.study == "factorial")
    dest = args.out or RESULTS/"air"
    with session(dest/f"{args.study}-{args.run}.jsonl.gz", seed,
                 [str(HERE/k) for k in FILES]) as run, tvm_ffi.use_torch_stream():
        air = Air()
        run.tags = dict(run=args.run, study=args.study)
        run.write("hardware", sha=VERSIONS, hashes=air.hashes, tvm_ffi=tvm_ffi.__version__,
                  l2=torch.cuda.get_device_properties(0).L2_cache_size,
                  smoke=args.smoke, hw=telemetry())
        fn = bridge if args.study == "bridge" else controls
        fn(run, air, args.run, seed, args.smoke)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--study", choices=["bridge", "factorial"], required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
