"""Build the unchanged small-token GEMM for the AWQ dispatch negative control."""
import ast
from pathlib import Path
import json
import os

from experiments.pilot.assets import digest
from .native_build import ROOT, git, records, PREFACE, OPTIONS, save, sha
from .build import RESULTS
from .stats import write_csv

FOLDER = ROOT/"awq_fixed"
GEMM = "csrc/quantization/awq/gemm_kernels.cu"
HEADER = "csrc/quantization/awq/dequantize.cuh"
METHOD = "vllm/model_executor/layers/quantization/auto_awq.py"
TAG = "nx_awq_fixed"


def extract(sha1):
    body = git("vllm", "show", sha1+":"+GEMM)
    kernel = body[body.index('#include "quantization/awq'):body.rindex("__global__", 0,
                                                                      body.index("dequantize_weights("))]
    dispatch = body[body.index("torch::stable::Tensor awq_gemm("):]
    cu = kernel+"\n}\n}\n"+dispatch
    cu = (cu.replace("torch::stable::Tensor", "torch::Tensor")
          .replace("torch::stable::accelerator::DeviceGuard", "c10::cuda::CUDAGuard")
          .replace(".get_device_index()", ".get_device()")
          .replace("get_current_cuda_stream()", "at::cuda::getCurrentCUDAStream()")
          .replace("torch::headeronly::Half", "at::Half")
          .replace("torch::stable::empty(", "at::empty(")
          .replace("_in_feats.scalar_type(), std::nullopt, _in_feats.device()", "_in_feats.options()")
          .replace("torch::stable::sum(", "at::sum(")
          .replace("torch::headeronly::IntHeaderOnlyArrayRef", "at::IntArrayRef"))
    assert "torch::stable" not in cu and "torch::headeronly" not in cu
    header = git("vllm", "show", sha1+":"+HEADER)
    python = git("vllm", "show", sha1+":"+METHOD)
    cls, = [s for s in ast.parse(python).body if isinstance(s, ast.ClassDef)
            and s.name == "AutoAWQLinearMethod"]
    f, = [s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name == "apply"]
    method = ast.get_source_segment(python, f)
    return PREFACE+cu, header, method


def build():
    from torch.utils.cpp_extension import load
    before, after = [extract(records()[63590][side]) for side in ("before", "after")]
    assert before == after, "negative control path changed"
    cu, header, method = before
    save(FOLDER/"gemm.cu", cu)
    save(FOLDER/HEADER, header)
    save(FOLDER/"method.py", method)
    bind = """#include <torch/extension.h>
using T = at::Tensor;
T awq_gemm(T, T, T, T, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &awq_gemm); }
"""
    save(FOLDER/"bindings.cpp", bind)
    so = load(TAG, [str(FOLDER/f) for f in ("bindings.cpp", "gemm.cu")],
              extra_include_paths=[str(FOLDER/"csrc")], extra_cuda_cflags=OPTIONS,
              build_directory=str(FOLDER), verbose=True).__file__
    save(FOLDER/"so.txt", str(so))
    write_csv(RESULTS/"fixed_gemm.csv", [dict(pr=63590, cu=sha(cu), header=sha(header),
                                              method=sha(method), binary=digest(Path(so)), binding=sha(bind))])


if __name__ == "__main__":
    build()
