"""Fresh paired reductions, including a one-factor shared row cache ablation."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import torch
import tilelang
import tilelang.language as T

from .common import RESULTS, ROOT, compare, load_py, session, suite, sync_time


@tilelang.jit
def _uncached(M, N, blk=4096, threads=256):
    # Match experiments/cliff/opt/log_softmax_tilelang.py reductions, including
    # tile order. Re-read the original input instead of staging the entire row.
    nt = N // blk

    @T.prim_func
    def func(A: T.Tensor((M, N), "float16"), C: T.Tensor((M, N), "float16")):
        with T.Kernel(M, threads=threads) as bx:
            tile = T.alloc_fragment((blk,), "float32")
            part = T.alloc_fragment((1,), "float32")
            mx = T.alloc_fragment((1,), "float32")
            sm = T.alloc_fragment((1,), "float32")
            lse = T.alloc_fragment((1,), "float32")
            mx[0] = T.float32(-3.0e38)
            for t in T.serial(nt):
                for j in T.Parallel(blk):
                    tile[j] = T.cast(A[bx, t * blk + j], "float32")
                T.reduce(tile, part, "max", dim=0, clear=True)
                mx[0] = T.max(mx[0], part[0])
            sm[0] = T.float32(0)
            for t in T.serial(nt):
                for j in T.Parallel(blk):
                    tile[j] = T.exp(T.cast(A[bx, t * blk + j], "float32") - mx[0])
                T.reduce(tile, part, "sum", dim=0, clear=True)
                sm[0] = sm[0] + part[0]
            lse[0] = T.log(sm[0]) + mx[0]
            for t in T.serial(nt):
                for j in T.Parallel(blk):
                    C[bx, t * blk + j] = T.cast(
                        T.cast(A[bx, t * blk + j], "float32") - lse[0], "float16")
    return func


def resources(kernel):
    source = kernel.get_kernel_source()
    path = Path(kernel.adapter.libpath)
    if not path.exists():
        path = next(p.with_name("kernel_lib.so") for p in
                    (Path.home()/".tilelang/cache").glob("*/kernel.cu")
                    if p.read_text().strip() == source.strip())
    usage = subprocess.check_output(["cuobjdump", "-res-usage", path], text=True)
    sass = subprocess.check_output(["cuobjdump", "-sass", path], text=True)
    info = dict(sha=hashlib.sha256(source.encode()).hexdigest())
    for key in ("REG", "STACK", "LOCAL", "SHARED"):
        info[key] = int(re.search(rf"\b{key}:(\d+)", usage)[1])
    for key in ("LDL", "STL", "LDS", "STS", "LDG", "STG", "BAR"):
        info[key] = len(re.findall(rf"\b{key}\b", sass))
    return info


def variants(op, m, n):
    sys.path.insert(0, str(ROOT / "ViperBench"))
    if op == "logsumexp":
        os.environ["_LSE_REEXEC"] = "1"
        from experiments.opt_kernels import logsumexp_opt as opt
        x = torch.randn(m, n, device="cuda")
        base = suite(op, "tilelang", {"block_M": 2, "threads": 256})
        fns = dict(library=lambda: torch.logsumexp(x, -1), suite=lambda: base.logsumexp(x))
        kernels = dict(suite=lambda: base._logsumexp_kernel(m, n, bM=2))
        for width in (512, 1024, 2048, 4096, 8192):
            key = f"frag{width}"
            kernels[key] = lambda width=width: opt._logsumexp_kernel(m, n, bN=width)
            fns[key] = (lambda: opt.run(x)) if width == 2048 else (lambda key=key: kernels[key]()(x))
        return fns, kernels, 1e-5

    with patch("tuning.cache.get_best_config", return_value=None):
        naive, opt = [load_py(f"{kind}_{op}", ROOT / "experiments" / "cliff" /
                              kind / f"{op}_tilelang.py") for kind in ("naive", "opt")]
    if op == "layer_norm":
        x, w, b = [torch.randn(size, device="cuda", dtype=torch.bfloat16)
                   for size in ((m, n), (n,), (n,))]
        fns = dict(library=lambda: torch.nn.functional.layer_norm(x, (n,), w, b),
                   before=lambda: naive.layer_norm(x, w, b), after=lambda: opt.layer_norm(x, w, b),
                   after128=lambda: opt._layer_norm_kernel(m, n, threads=128)(x, w, b))
        kernels = dict(before=lambda: naive._layer_norm_kernel(m, n),
                       after=lambda: opt._layer_norm_kernel(m, n),
                       after128=lambda: opt._layer_norm_kernel(m, n, threads=128))
        return fns, kernels, 1e-2

    x = torch.randn(m, n, device="cuda", dtype=torch.float16)
    fns = dict(library=lambda: getattr(torch, op)(x, -1),
               before=lambda: getattr(naive, op)(x), after=lambda: getattr(opt, op)(x))
    kernels = dict(after=lambda: getattr(opt, f"_{op}_row_kernel")(m, n, 4096, 256, "float16"))
    if op == "log_softmax":
        from experiments.opt_kernels import log_softmax_opt as streaming

        def call(fn):
            y = torch.empty_like(x)
            fn(x, y)
            return y

        kernels.update(before=lambda: naive._log_softmax_kernel(m, n),
                       reread=lambda: _uncached(m, n),
                       after128=lambda: opt._log_softmax_row_kernel(m, n, 4096, 128, "float16"),
                       stream=lambda: streaming._log_softmax_kernel(m, n))
        fns.update(reread=lambda: call(kernels["reread"]()),
                   after128=lambda: call(kernels["after128"]()), stream=lambda: streaming.run(x))
    return fns, kernels, 1e-3


@torch.inference_mode()
def measure(run, op, m, n):
    print(op, m, n, flush=True)
    run.tags = dict(op=op, m=m, n=n)
    fns, kernels, tol = variants(op, m, n)
    ref = fns["library"]()
    for name, fn in fns.items():
        start = sync_time()
        out = fn()
        elapsed = sync_time()-start
        stats = compare(out, ref, tol)
        usage = resources(kernels[name]()) if name in kernels else {}
        if op == "layer_norm":
            stats["historical"] = torch.allclose(out.float(), ref.float(), atol=.02, rtol=.05)
        run.write("check", arm=name, tol=tol, setup_s=elapsed, resources=usage, **stats)
        print(name, stats, usage, flush=True)
    graphs = run.capture(fns, "graph")
    for name, (replay, out) in graphs.items():
        replay()
        assert torch.equal(out, fns[name]()), name
    run.bench({name: g[0] for name, g in graphs.items()}, "graph", blocks=25)
    run.bench(fns, "direct", blocks=25)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    cases = [("log_softmax", 4096, n) for n in (32768, 8192, 16384, 24576)]
    cases += [("softmax", 4096, 32768), ("logsumexp", 8192, 16384), ("layer_norm", 8192, 8192)]
    with session(args.out / f"reductions{args.run}.jsonl.gz", 7700+args.run, ["reductions.py"]) as r:
        for case in (cases if args.run == 0 else reversed(cases)):
            measure(r, *case)
