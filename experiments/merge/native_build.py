"""Git translation units for independent INT8, AWQ and MoE dispatch checks.

Only edited inputs are generated in MERGE_CACHE. Keep the exact device code
and a hash of every original input. Expose standard torch bindings on 2.8.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .build import CACHE, HERE, RESULTS, DATA
from .stats import write_csv

GIT = Path(os.environ.get("MERGE_DATA", DATA))
ROOT = CACHE/"native"
SOURCES = dict(dynamic="csrc/quantization/compressed_tensors/int8_quant_kernels.cu",
               group="csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu",
               awq="csrc/quantization/awq/gemm_kernels.cu",
               routing="sgl-kernel/csrc/moe/moe_topk_softmax_kernels.cu")
HEADERS = dict(dynamic=["csrc/dispatch_utils.h", "csrc/quantization/vectorization_utils.cuh",
                        "csrc/quantization/vectorization.cuh"],
               group=["csrc/libtorch_stable/quantization/"+k+".cuh"
                      for k in ("vectorization_utils", "vectorization")],
               awq=["csrc/quantization/awq/dequantize.cuh"], routing=["sgl-kernel/include/utils.h"])
SIG = dict(dynamic="void dynamic_scaled_int8_quant(T&, T const&, T&, std::optional<T> const&);",
           group="void per_token_group_quant_8bit(T const&, T&, T&, int64_t, double, double, double, bool);",
           awq="T awq_dequantize(T, T, T, int64_t, int64_t, int64_t);",
           routing="void topk_softmax(T&, T&, T&, const bool, const double, const c10::optional<T>&);")
OPTIONS = ["-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
           "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
           "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
PREFACE = """#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#define STD_TORCH_CHECK TORCH_CHECK
#define VLLM_STABLE_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \\
   AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, TYPE, NAME, __VA_ARGS__)
#define VLLM_STABLE_DISPATCH_FP8_TYPES(...) TORCH_CHECK(false, "INT8 only")
"""


def records():
    with (HERE/"native.csv").open() as f:
        return {int(x["pr"]): x for x in csv.DictReader(f)}


def git(project, *args):
    return subprocess.check_output(["git", "-C", GIT/project, *args], text=True)


def code(unit, api):
    """Map newer framework ABI references to 2.8. Kernel text remains verbatim."""
    if api == "group":
        start = unit.index("#include <cmath>")
        end = unit.index("\n}", unit.index("void per_token_group_quant_8bit("))+2
        unit = unit[start:end]
        unit = re.sub(r'^#include "libtorch_stable/(?:torch|dispatch)_utils.h"$', "", unit, flags=re.M)
        assert "packed(" not in unit and unit.count("void per_token_group_quant_8bit(") == 1
    elif api == "awq":
        start = unit.rindex("__global__", 0, unit.index("dequantize_weights("))
        end = unit.index("\n}", unit.index("torch::stable::Tensor awq_dequantize("))+2
        prefix = ('#include <cuda_fp16.h>\n#include "quantization/awq/dequantize.cuh"\n'
                  'namespace vllm {\nnamespace awq {\n')
        unit = prefix+unit[start:end]
        unit = unit.replace("torch::stable::empty({in_c, out_c}, _scaling_factors.scalar_type(),"
                            "\n                           std::nullopt, _scaling_factors.device())",
                            "at::empty({in_c, out_c}, _scaling_factors.options())")
        unit = unit.replace("torch::headeronly::Half", "at::Half")
    else:
        return unit
    out = (unit.replace("torch::stable::Tensor", "torch::Tensor")
           .replace("torch::stable::accelerator::DeviceGuard", "c10::cuda::CUDAGuard")
           .replace("torch::headeronly::ScalarType", "at::ScalarType")
           .replace(".get_device_index()", ".get_device()")
           .replace("get_current_cuda_stream()", "at::cuda::getCurrentCUDAStream()"))
    assert "torch::stable" not in out and "torch::headeronly" not in out
    return PREFACE+out+"\n"


def save(path, contents):
    if path.exists() and path.read_text() == contents:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(contents)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(pr, side):
    row = records()[pr]
    project, api, commit = row["project"], row["api"], row[side]
    assert git(project, "rev-parse", row["after"]+"^1").strip() == row["before"]
    tag = f"nx_{pr}_{side}"
    dest = ROOT/tag
    unit = SOURCES[api]
    hashes = {}
    for filename in [unit]+HEADERS[api]:
        if pr == 19233 and side == "before" and "vectorization" in filename:
            continue
        original = git(project, "show", commit+":"+filename)
        hashes[filename] = sha(original)
        if filename == unit:
            value = code(original, api)
        elif api == "group":
            value = original.replace("<torch/headeronly/util/", "<c10/util/")
        else:
            value = original
        save(dest/filename, value)
    signature = SIG[api]
    name = signature.split("(")[0].split()[1]
    bind = ('#include <torch/extension.h>\nusing T=at::Tensor;\n'+signature+
            '\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run", &'+name+');}\n')
    save(dest/"bindings.cpp", bind)
    save(dest/"input.json", json.dumps(hashes, sort_keys=True))
    return tag, dest, unit


def worker(pr, side):
    from torch.utils.cpp_extension import load
    tag, dest, unit = prepare(pr, side)
    paths = [dest/"csrc" if pr != 25775 else dest/"sgl-kernel/include"]
    so = load(tag, [str(dest/"bindings.cpp"), str(dest/unit)],
              extra_include_paths=list(map(str, paths)), extra_cuda_cflags=OPTIONS,
              build_directory=str(dest), verbose=True).__file__
    save(dest/"so.txt", str(so))


def load_one(pr, side):
    from experiments.pilot.common import load_py
    tag = f"nx_{pr}_{side}"
    return load_py(tag, Path((ROOT/tag/"so.txt").read_text())).run


def build_one(pr, side):
    tag, dest, unit = prepare(pr, side)
    start = time.monotonic()
    cmd = [sys.executable, "-u", "-m", "experiments.merge.native_build", "--worker", str(pr), side]
    with (dest/"build.log").open("w") as f:
        res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    result = dict(pr=pr, side=side, status=res.returncode, wall_s=round(time.monotonic()-start, 4),
                  commit=records()[pr][side], files=(dest/"input.json").read_text(),
                  compiled=sha((dest/unit).read_text()), binding=sha((dest/"bindings.cpp").read_text()))
    if res.returncode == 0:
        result.update(binary=hashlib.sha256(Path((dest/"so.txt").read_text()).read_bytes()).hexdigest())
    save(dest/"result.json", json.dumps(result))
    print(pr, side, res.returncode, result["wall_s"], flush=True)
    return result


def main(args):
    if args.worker:
        return worker(int(args.worker[0]), args.worker[1])
    from concurrent.futures import ThreadPoolExecutor
    todo = [(i, s) for i in records() for s in ("before", "after")]
    selected = [(i, s) for i, s in todo if not args.only or i in args.only]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        output = list(pool.map(lambda pair: build_one(*pair), selected))
    files = [ROOT/f"nx_{i}_{s}"/"result.json" for i, s in todo]
    if all(f.exists() for f in files):
        write_csv(RESULTS/"native_builds.csv", [json.loads(f.read_text()) for f in files])
    assert not any(row["status"] for row in output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", nargs=2)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--only", type=int, nargs="+")
    main(p.parse_args())
