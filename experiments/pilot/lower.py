"""Cross-lower unmodified sources, then use identical nvcc flags for both stacks.

Run twice under different TileLang imports with no GPU visible. All SM90a results
are static. Runtime comparisons use the sm80 binaries in version_test.py.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import tilelang
from tilelang import tvm
from tilelang.env import CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH

from .assets import DATA, digest
from .report import RESULTS, save

STACKS = {"0.1.6.post1": "old", "0.1.11": "new"}


def cases():
    os.environ["_LSE_REEXEC"] = "1"
    from experiments.cliff.naive.log_softmax_tilelang import _log_softmax_kernel
    from experiments.cliff.opt.log_softmax_tilelang import _log_softmax_row_kernel
    from experiments.cliff.opt.softmax_tilelang import _softmax_row_kernel
    from experiments.opt_kernels.logsumexp_opt import _logsumexp_kernel
    yield "before", _log_softmax_kernel, (4096, 32768, 128)
    yield "log_softmax", _log_softmax_row_kernel, (4096, 32768, 4096, 256, "float16")
    yield "softmax", _softmax_row_kernel, (4096, 32768, 4096, 256, "float16")
    for width in (512, 1024, 2048, 4096, 8192):
        yield f"frag{width}", _logsumexp_kernel, (8192, 16384, "float32", 2, width, 128, 4)


def lower(op, args, arch):
    target = tvm.target.Target(dict(kind="cuda", arch="sm_" + arch))
    with tvm.transform.PassContext(opt_level=3), target:
        prim = (op.get_tir if hasattr(op, "get_tir") else op.__wrapped__)(*args)
        artifact = tilelang.lower(prim, target=target)
    source = artifact.kernel_source
    func, = artifact.device_mod.functions.values()
    attrs = func.attrs
    grid = {str(k): int(v) for k, v in attrs["thread_extent"].items()}
    assert set(grid) <= {"blockIdx.x", "threadIdx.x", "threadIdx.y", "threadIdx.z"}
    assert grid.get("threadIdx.y", 1) == grid.get("threadIdx.z", 1) == 1
    assert re.search(r"func_kernel\(.*__restrict__ A, .*__restrict__ C\)", source)
    return source, dict(blocks=grid["blockIdx.x"], threads=grid["threadIdx.x"],
                        shared=int(attrs.get("dyn_shared_memory_buf", 0)))


def compile_one(item):
    info, stem = item
    binary = stem.with_suffix(".cubin")
    cmd = ["nvcc", "-std=c++17", "-w", "-lineinfo", "--cubin", "-I"+CUTLASS_INCLUDE_DIR,
           "-I"+TILELANG_TEMPLATE_PATH, "-arch=sm_"+info["sm"], "-Xptxas=-v",
           stem.with_suffix(".cu"), "-o", binary]
    start = time.perf_counter()
    build = subprocess.run(cmd, text=True, capture_output=True)
    if build.returncode:
        raise RuntimeError(build.stderr[-2000:])
    info["build_s"] = round(time.perf_counter()-start, 4)
    info["cubin_sha"] = digest(binary)
    for field in ["stack frame", "spill stores", "spill loads"]:
        found = re.search(rf"(\d+) bytes {field}", build.stderr)
        info[field.replace(" ", "_")] = int(found[1]) if found else None
    info["registers"] = int(re.search(r"Used (\d+) registers", build.stderr)[1])
    sass = subprocess.check_output(["cuobjdump", "-sass", binary], text=True)
    for key in ("LDL", "STL", "LDS", "STS", "LDG", "STG", "BAR"):
        info[key] = len(re.findall(rf"\b{key}\b", sass))
    print(info["sm"], info["case"], info["registers"], info["stack_frame"], info["STG"], flush=True)
    return info


def main(args):
    tag = STACKS[tilelang.__version__]
    folder = DATA / "codegen" / tag
    folder.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    snippets = {}
    for key, op, argv in cases():
        for sm in ("80", "90a"):
            start = time.perf_counter()
            cuda, launch = lower(op, argv, sm)
            info = dict(version=tilelang.__version__, case=key, sm=sm, **launch,
                        lower_s=round(time.perf_counter()-start, 4),
                        cuda_sha=hashlib.sha256(cuda.encode()).hexdigest())
            stem = folder / f"{key}_{sm}"
            stem.with_suffix(".cu").write_text(cuda)
            lines = [line.strip() for line in cuda.splitlines()
                     if "threadIdx.x) == 0" in line or "*(uint4*)(C +" in line or "C[" in line
                     or "< 512;" in line]
            snippets[stem.name] = lines
            info["thread0_guard"] = int(any("threadIdx.x) == 0" in l for l in lines))
            info["distributed_store"] = int(any("threadIdx.x" in l and "C +" in l for l in lines))
            jobs.append((info, stem))
    (args.out / f"codegen_{tag}.json").write_text(json.dumps(snippets, indent=2)+"\n")
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(compile_one, jobs))
    save(args.out / f"codegen_{tag}.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--jobs", type=int, default=4)
    main(parser.parse_args())
