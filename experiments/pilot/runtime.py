"""Replicate historical before/after pairs through two native JIT runtimes on A100."""
import argparse
import gc
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch
import tilelang

from .assets import digest
from .common import ROOT, RESULTS, session, compare, suite, sync_time, load_py
from .layout import patched, BASE
from .lower import STACKS
from .writeback import reuse_tile

CASES = ("log_softmax", "softmax", "logsumexp", "max_reduction", "mean_reduction",
         "argmax", "batched_matmul", "conv2d", "rms_norm", "layer_norm")
CONFIG = {
    "logsumexp": dict(block_M=2, threads=256),
    "layer_norm": dict(threads=32),
    "rms_norm": dict(threads=32),
    "argmax": dict(block_M=16, block_K=32, threads=128),
    "max_reduction": dict(block_M=16, block_K=32, threads=128),
    "conv2d": dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, NUM_STAGES=2),
    "batched_matmul": dict(block_N=64, block_K=64, threads=256),
}


def inputs(op):
    def new(*shape, dtype=torch.float16):
        return torch.randn(*shape, dtype=dtype, device="cuda")
    if op in ("log_softmax", "softmax"):
        return (new(4096, 32768),)
    if op == "logsumexp":
        return (new(8192, 16384, dtype=torch.float32),)
    if op in ("argmax", "max_reduction"):
        return new(8192, 32768), 1
    if op == "mean_reduction":
        return new(8192, 32768, dtype=torch.float32), 1
    if op == "batched_matmul":
        return new(128, 2048), new(128, 2048, 2048)
    if op == "conv2d":
        return new(32, 256, 128, 128), new(256, 256, 3, 3), None, 1, 1
    if op == "rms_norm":
        return new(8192, 8192), (8192,), new(8192)
    if op == "layer_norm":
        return tuple(new(*s, dtype=torch.bfloat16) for s in ((8192, 8192), (8192,), (8192,)))
    raise KeyError(op)


def bind(run, op, args):
    cfg = CONFIG.get(op, {})
    sys.path.insert(0, str(ROOT / "ViperBench"))
    pt = suite(op, "pytorch")
    funcs = {"reference": getattr(pt, op)}
    if op == "logsumexp":
        os.environ["_LSE_REEXEC"] = "1"
        from experiments.opt_kernels.logsumexp_opt import run as optimized
        base = suite(op, "tilelang", cfg)
        layout, diff = patched(STACKS[tilelang.__version__])
        run.write("edit", diff=diff, parent=digest(BASE))
        funcs.update(before=base.logsumexp, after=optimized, annotated=layout.run)
    else:
        with patch("tuning.cache.get_best_config", return_value=cfg):
            for variant, arm in [("naive", "before"), ("opt", "after")]:
                path = ROOT / "experiments" / "cliff" / variant / f"{op}_tilelang.py"
                mod = load_py(f"snapshot_{variant}_{op}", path)
                run.write("kernel", variant=variant, cfg=getattr(mod, "_TUNED", None),
                          sha=digest(path))
                funcs[arm] = getattr(mod, op)
            if op in ("softmax", "log_softmax"):
                module, diff = reuse_tile(op)
                run.write("edit", diff=diff, parent=digest(path))
                funcs["reuse_tile"] = getattr(module, op)
    if op == "conv2d":
        # The archived im2col implementation returns FP32 for FP16 inputs.
        # Keep the original arm and also include the cost of satisfying the ABI.
        funcs["before_fp16"] = lambda *x: funcs["before"](*x).to(x[0].dtype)
    return {key: lambda fn=fn: fn(*args) for key, fn in funcs.items()}


def parts(out):
    return out if isinstance(out, tuple) else (out,)


def metrics(y, ref):
    assert y.shape == ref.shape
    same_type = y.dtype == ref.dtype
    if not y.is_floating_point():
        exact = same_type and torch.equal(y, ref)
        return dict(strict=exact, loose=exact, exact=exact, wrong=int((y != ref).sum()),
                    finite=True, tol=0, dtype=str(y.dtype), reference_dtype=str(ref.dtype),
                    same_type=same_type)
    tol = {torch.float16: 1e-3, torch.bfloat16: 1e-2, torch.float32: 1e-5}[ref.dtype]
    stats = compare(y.float(), ref.float(), tol)
    stats["values_strict"] = stats["strict"]
    stats["strict"] &= same_type
    stats["exact"] &= same_type
    delta = (y.float() - ref.float()).abs()
    budget = tol + tol * ref.float().abs()
    return dict(**stats, loose=same_type and bool((delta <= 2*budget).all()), wrong=int((delta > budget).sum()),
                tol=tol, dtype=str(y.dtype), reference_dtype=str(ref.dtype), same_type=same_type)


@torch.inference_mode()
def measure(run, op, seed):
    print(op, seed, flush=True)
    torch.manual_seed(seed)
    args = inputs(op)
    run.tags = dict(op=op, shape=list(args[0].shape), seed=seed)
    funcs = bind(run, op, args)
    ref = parts(funcs["reference"]())
    for name, fn in funcs.items():
        t = sync_time()
        vals = parts(fn())
        elapsed = sync_time()-t
        marks = [metrics(y, z) for y, z in zip(vals, ref, strict=True)]
        run.write("check", arm=name, outputs=marks, setup_s=elapsed)
        print(op, name, round(elapsed, 2), marks, flush=True)
        del vals
    if "reuse_tile" in funcs:
        run.write("equivalence", **compare(funcs["reuse_tile"](), funcs["after"]()))
    graphs = run.capture(funcs, "graph", warm=2)
    for k, (replay, y) in graphs.items():
        replay()
        assert all(torch.equal(a, b) for a, b in zip(parts(y), parts(funcs[k]()), strict=True)), k
    for phase, functions in (("graph", {k: g[0] for k, g in graphs.items()}), ("direct", funcs)):
        samples = run.bench(functions, phase, blocks=21, warm=2)
        print(op, phase, {k: round(statistics.median(x), 3) for k, x in samples.items()}, flush=True)
    run.write("end_op", peak=torch.cuda.max_memory_allocated())


def main(args):
    tag = STACKS[tilelang.__version__]
    seed = 40600 + args.run*100
    with session(args.out / f"runtime_{tag}{args.run}.jsonl.gz", seed,
                 ["runtime.py", "lower.py", "layout.py", "writeback.py", "STACK.md"]) as run:
        # Four private conv2d graph pools plus another im2col call do
        # not fit after running the large serial normalization kernels.
        # Keep seeds tied to the original list, reversing the other nine.
        order = CASES if args.run == 0 else ("conv2d", *(op for op in reversed(CASES) if op != "conv2d"))
        for op in order:
            measure(run, op, seed + CASES.index(op))
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--out", type=Path, default=RESULTS)
    main(cli.parse_args())
