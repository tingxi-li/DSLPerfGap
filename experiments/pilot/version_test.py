"""Interleave two compilers' sm80 binaries under the same CUDA driver and wrappers."""
import argparse
import csv
import ctypes as ct
from pathlib import Path
import statistics

import torch

from .assets import DATA, digest
from .common import RESULTS, compare, session


class Loaded:
    def __init__(self, file, info):
        assert torch.cuda.get_device_capability() == (8, 0)
        assert info["sm"] == "80" and file.stem.endswith("_80")
        assert digest(file) == info["cubin_sha"] and digest(file.with_suffix(".cu")) == info["cuda_sha"]
        self.driver = ct.CDLL("libcuda.so.1")
        self.module, self.fn = ct.c_void_p(), ct.c_void_p()
        self.blocks = int(info["blocks"])
        self.threads = int(info["threads"])
        self.shared = int(info["shared"])
        self.check(self.driver.cuModuleLoad(ct.byref(self.module), bytes(file)))
        self.check(self.driver.cuModuleGetFunction(ct.byref(self.fn), self.module, b"func_kernel"))
        if self.shared > 48*1024:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            self.check(self.driver.cuFuncSetAttribute(self.fn, 8, self.shared))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver status {code}")

    def __call__(self, x, y, threads=None):
        args = (ct.c_void_p * 2)(x.data_ptr(), y.data_ptr())
        ptrs = (ct.c_void_p * 2)(ct.addressof(args), ct.addressof(args)+ct.sizeof(ct.c_void_p))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.fn, self.blocks, 1, 1, threads or self.threads, 1, 1,
                                             self.shared, stream, ptrs, None))
        return y


def load_table(run, folder):
    kernels = {}
    for tag in ("old", "new"):
        for group in ("codegen", "layout"):
            with (folder / f"{group}_{tag}.csv").open() as f:
                for info in csv.DictReader(f):
                    if info["sm"] != "80":
                        continue
                    kind = info["case"]
                    file = DATA / "codegen" / tag / f"{kind}_80.cubin"
                    kernels[tag, kind] = Loaded(file, info)
                    run.write("binary", tag=tag, info=info)
    return kernels


def candidates(kernels, op, x):
    result = {"library": lambda: getattr(torch, op)(x, -1)}
    if op == "softmax":
        result["fallback"] = lambda: torch.softmax(x.float(), -1).half()
    for tag in ("old", "new"):
        if op == "log_softmax":
            def before(tag=tag):
                a = x.float()
                y = torch.zeros_like(a)
                return kernels[tag, "before"](a, y).half()
            result[f"{tag}_before"] = before
        if op == "logsumexp":
            for case in ("frag512", "frag1024", "frag2048", "frag4096", "frag8192", "layout"):
                def launch(kernel=kernels[tag, case]):
                    return kernel(x, x.new_empty(len(x)))
                result[f"{tag}_{case}"] = launch
        else:
            def after(tag=tag):
                return kernels[tag, op](x, torch.empty_like(x))
            result[f"{tag}_after"] = after
    if op == "logsumexp":
        # The unannotated 0.1.11 image assigns whole rows by thread parity.
        # Only threads 0 and 1 write. No inter-thread communication.
        source = (DATA / "codegen/new/frag2048_80.cu").read_text()
        assert "AllReduce" not in source and "__syncthreads" not in source
        assert source.count("threadIdx.x") == 3
        assert source.count("threadIdx.x) & 1") == 2 and "threadIdx.x) >> 1) == 0" in source
        core = kernels["new", "frag2048"]
        assert core.threads == 128 and core.shared == 0
        for t in (2, 32, 64):
            result[f"new_threads{t}"] = lambda t=t: core(x, x.new_empty(len(x)), t)
    return result


@torch.inference_mode()
def collect(run, op, funcs, shape, blocks=21):
    m, n = shape
    run.tags = dict(op=op, m=m, n=n)
    ref = funcs["library"]()
    tol = 1e-5 if op == "logsumexp" else 1e-3
    for name, fn in funcs.items():
        out = fn()
        check = compare(out, ref, tol)
        if name.startswith("new_threads"):
            check["same_output"] = torch.equal(out, funcs["new_frag2048"]())
            assert check["same_output"]
        run.write("check", arm=name, **check, tol=tol)
        print(op, name, check, flush=True)
        assert check["finite"]
    graphs = run.capture(funcs, "graph", warm=1)
    for name, (replay, out) in graphs.items():
        replay()
        assert torch.equal(out, funcs[name]())
    samples = run.bench({name: g[0] for name, g in graphs.items()}, "graph", blocks=blocks, warm=2)
    print(op, {k: round(statistics.median(v), 3) for k, v in samples.items()}, flush=True)


@torch.inference_mode()
def run_all(recorder, args):
    kernels = load_table(recorder, args.out)
    cases = ["log_softmax", "softmax", "logsumexp"]
    for op in (cases if args.run == 0 else reversed(cases)):
        lse = op == "logsumexp"
        x = torch.randn((8192, 16384) if lse else (4096, 32768), device="cuda",
                        dtype=torch.float32 if lse else torch.float16)
        collect(recorder, op, candidates(kernels, op, x), x.shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    a = cli.parse_args()
    with session(a.out / f"versions{a.run}.jsonl.gz", 10623+a.run,
                 ["version_test.py", "lower.py", "layout.py"]) as r:
        run_all(r, a)
