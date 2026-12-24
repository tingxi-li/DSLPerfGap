"""Diagnose a serial output loop in the pinned TileLang lowering on sm80."""
import argparse
import ctypes
import difflib
import hashlib
from pathlib import Path
import re
import statistics
import subprocess

import torch
from tilelang.jit.adapter.libgen import LibraryGenerator

from .common import RESULTS, session, suite, sync_time, compare


def redistribute(source, lanes):
    # Each output iteration owns one disjoint uint4. Keep the block size,
    # preceding instructions and shared-memory allocation unchanged.
    assert lanes in (32, 256)
    pattern = (r"if \(\(\(int\)threadIdx\.x\) == 0\) \{\s+#pragma unroll\s+"
               r"for \(int (i_\d+) = 0; \1 < 512; \+\+\1\) \{")
    match = re.search(pattern, source)
    if not match or len(re.findall(pattern, source)) != 1:
        raise ValueError("Expected precisely one serialized 4096-element output loop")
    name = match[1]
    body = source[match.end():].split("\n      }")[0]
    assert "*(uint4*)(C +" in body and "__syncthreads" not in body and "threadIdx" not in body
    replacement = (f"if (((int)threadIdx.x) < {lanes}) {{\n      #pragma unroll\n"
                   f"      for (int {name} = (int)threadIdx.x; {name} < 512; {name} += {lanes}) {{")
    return source[:match.start()] + replacement + source[match.end():]


def build(kernel, code):
    lib = LibraryGenerator(kernel.adapter.target)
    lib.assign_pass_configs(kernel.adapter.lib_generator.pass_configs or {})
    lib.assign_compile_flags(kernel.adapter.lib_generator.compile_flags or [])
    lib.update_lib_code(code)
    lib.compile_lib()
    dll = lib.load_lib()
    dll.get_last_error.restype = ctypes.c_char_p
    assert dll.init() == 0, dll.get_last_error()
    dll.call.argtypes = [ctypes.c_void_p] * 3
    sass = subprocess.check_output(["cuobjdump", "-sass", lib.libpath], text=True)
    count = len(re.findall(r"\bSTG\b", sass))
    resources = subprocess.check_output(["cuobjdump", "-res-usage", lib.libpath], text=True)
    registers = int(re.search(r"REG:(\d+)", resources)[1])
    lib.remove_lib()
    Path(lib.srcpath).unlink()

    def launch(x):
        y = torch.empty_like(x)
        status = dll.call(x.data_ptr(), y.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(dll.get_last_error())
        return y
    return launch, count, registers


@torch.inference_mode()
def probe(run, op, n):
    m = 4096
    run.tags = dict(op=op, m=m, n=n)
    fn = getattr(suite(op, "tilelang"), f"_{op}_row_kernel")(m, n, 4096, 256, "float16")
    source = fn.adapter.get_kernel_source()
    if 'extern "C" int call(' not in source:
        source = Path(fn.adapter.libpath).with_name("wrapped_kernel.cu").read_text()
    assert "dim3(256, 1, 1)" in source
    assert torch.cuda.get_device_capability() == (8, 0)
    x = torch.randn((m, n), device="cuda", dtype=torch.float16)
    ref = getattr(torch, op)(x, -1)
    original = torch.empty_like(x)
    fn(x, original)
    run.write("input", launch=next(line.strip() for line in source.splitlines() if "<<<" in line),
              sha=hashlib.sha256(source.encode()).hexdigest(), **compare(original, ref))
    funcs = {"library": lambda: getattr(torch, op)(x, -1)}

    def as_is():
        y = torch.empty_like(x)
        fn(x, y)
        return y

    funcs["pinned"] = as_is
    for lanes in (1, 32, 256):
        code = redistribute(source, lanes) if lanes > 1 else source
        start = sync_time()
        launch, stores, regs = build(fn, code)
        cost = sync_time() - start
        out = launch(x)
        assert torch.equal(original, out)
        run.write("probe", lanes=lanes, exact=True, setup_s=cost, stg=stores, regs=regs,
                  sha=hashlib.sha256(code.encode()).hexdigest(),
                  diff=list(difflib.unified_diff(source.splitlines(), code.splitlines(), n=1)))
        funcs[f"lanes{lanes}"] = lambda launch=launch: launch(x)

    graphs = run.capture(funcs, "graph")
    for name, (replay, y) in graphs.items():
        replay()
        assert torch.equal(y, ref if name == "library" else original)
    samples = run.bench({name: g[0] for name, g in graphs.items()}, "graph", blocks=31)
    print(op, n, {k: statistics.median(v) for k, v in samples.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    with session(args.out / f"stores{args.run}.jsonl.gz", 8010+args.run, ["store_probe.py"]) as r:
        for operator in ("log_softmax", "softmax"):
            for width in (32768, 8192):
                probe(r, operator, width)
