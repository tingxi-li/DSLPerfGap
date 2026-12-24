"""Test launch width on the SAME sm80 image and intermediate rounding in LayerNorm."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import torch
import tilelang
import tilelang.language as T

from .assets import digest
from .common import RESULTS, suite, session, compare


@tilelang.jit(out_idx=[3])
def _stable(m, n):
    @T.prim_func
    def func(X: T.Tensor((m, n), "bfloat16"), W: T.Tensor((n,), "bfloat16"),
             B: T.Tensor((n,), "bfloat16"), Y: T.Tensor((m, n), "bfloat16")):
        with T.Kernel(m, threads=256) as bx:
            row = T.alloc_fragment((n,), "float32")
            mu = T.alloc_fragment((1,), "float32")
            var = T.alloc_fragment((1,), "float32")
            centered = T.alloc_fragment((n,), "float32")
            out = T.alloc_fragment((n,), "bfloat16")
            for j in T.Parallel(n):
                row[j] = T.cast(X[bx, j], "float32")
            T.reduce(row, mu, "sum", dim=0, clear=True)
            mu[0] = mu[0] / T.float32(n)
            for j in T.Parallel(n):
                centered[j] = row[j] - mu[0]
                row[j] = centered[j] * centered[j]
            T.reduce(row, var, "sum", dim=0, clear=True)
            var[0] = var[0] / T.float32(n)
            for j in T.Parallel(n):
                out[j] = T.cast(centered[j] / T.sqrt(var[0] + T.float32(1e-5))
                                * T.cast(W[j], "float32") + T.cast(B[j], "float32"), "bfloat16")
            T.copy(out, Y[bx, 0:n])
    return func


def load_same_image(run, kernel):
    """Re-launch the original binary without changing nvcc flags or bounds."""
    assert torch.cuda.get_device_capability() == (8, 0)
    source = kernel.adapter.get_kernel_source()
    assert "threadIdx" not in source and "float row[8192]" in source
    assert "(B, W, X, Y)" in source
    driver = ct.CDLL("libcuda.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver status {code}")

    mod, fn = ct.c_void_p(), ct.c_void_p()
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["cuobjdump", "--extract-elf", "all", kernel.adapter.libpath], cwd=d, check=True)
        cubin = max(Path(d).glob("*.sm_80.cubin"), key=lambda p: p.stat().st_size)
        check(driver.cuModuleLoad(ct.byref(mod), bytes(cubin)))
        check(driver.cuModuleGetFunction(ct.byref(fn), mod, b"func_kernel"))
        run.write("binary", sha=digest(cubin), thread_refs=source.count("threadIdx"),
                  launch=next(l.strip() for l in source.splitlines() if "<<<" in l))

    def launch(x, w, b, threads):
        out = torch.zeros_like(x, dtype=torch.float32)
        tensors = b.float(), w.float(), x.float(), out
        params = (ct.c_void_p * 4)(*[t.data_ptr() for t in tensors])
        pointers = (ct.c_void_p * 4)(*[ct.addressof(params)+i*ct.sizeof(ct.c_void_p) for i in range(4)])
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(driver.cuLaunchKernel(fn, len(x), 1, 1, threads, 1, 1, 0, stream, pointers, None))
        return out.to(x.dtype)

    return launch


@torch.inference_mode()
def probe(run):
    from experiments.cliff.opt.layer_norm_tilelang import layer_norm
    m = n = 8192
    run.tags = dict(m=m, n=n, op="layer_norm")
    naive = suite("layer_norm", "tilelang")
    x, w, b = [torch.randn(s, device="cuda", dtype=torch.bfloat16) for s in ((m, n), (n,), (n,))]
    orig = naive.layer_norm(x, w, b)
    launch = load_same_image(run, naive._layer_norm_kernel(m, n))
    funcs = {f"naive{t}": lambda t=t: launch(x, w, b, t) for t in (1, 32, 128)}
    funcs.update(library=lambda: torch.nn.functional.layer_norm(x, (n,), w, b),
                 optimized=lambda: layer_norm(x, w, b), centered32=lambda: _stable(m, n)(x, w, b))
    ref = funcs["library"]()
    for arm, fn in funcs.items():
        y = fn()
        if arm.startswith("naive"):
            assert torch.equal(y, orig)
        err = (y.float()-ref.float()).abs()
        report = compare(y, ref, .01)
        run.write("check", arm=arm, matches_original=torch.equal(y, orig),
                  strict_fail=int((err > .01 + .01*ref.float().abs()).sum()),
                  loose_fail=int((err > .02 + .02*ref.float().abs()).sum()), **report)
        print(arm, report, flush=True)
    graphs = run.capture(funcs, "graph", warm=1)
    for arm, (replay, y) in graphs.items():
        replay()
        assert torch.equal(y, funcs[arm]())
    run.bench({name: g[0] for name, g in graphs.items()}, "graph", blocks=21, warm=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()
    with session(args.out / f"ln{args.run}.jsonl.gz", 6308+args.run, ["ln_probe.py"]) as r:
        probe(r)
