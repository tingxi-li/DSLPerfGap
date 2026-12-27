"""Pin the INT4 module and the actual corresponding fused MoE implementations."""
import os
from pathlib import Path
import subprocess
import tarfile
import time

from experiments.pilot.assets import digest
from .build import CACHE, RESULTS
from .moe_build import REPO, LAYERS, git
from .design import read
from .stats import write_csv

SHA = {"old": "04421dff8a05a81bbd5ed19545175066163a4082",
       "new": "90e88ab75632745c137647bf710d63997529fb89"}
ENTRY = LAYERS/"fused_moe.py"
WEIGHTS = LAYERS.parent/"quantization/moe_wna16.py"
ALIGN = "csrc/moe/moe_align_sum_kernels.cu"
ACT = "csrc/activation_kernels.cu"
GEMM = "csrc/moe/moe_wna16.cu"
BIND = """#include <torch/extension.h>
#include "moe/moe_ops.h"
void silu_and_mul(torch::Tensor&, torch::Tensor&);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  m.def("moe_align_block_size",&moe_align_block_size);
  m.def("sgl_moe_align_block_size",&sgl_moe_align_block_size);
  m.def("silu_and_mul",&silu_and_mul);
  m.def("moe_sum",&moe_sum);
  m.def("moe_wna16_gemm",&moe_wna16_gemm);
}
"""


def folder(arm="new"):
    return CACHE/"int4"/arm


def extract():
    old, new = SHA.values()
    assert git("rev-parse", new+"^1") == old
    assert not git("diff", "--name-only", old, new, "--", ALIGN, ACT, str(WEIGHTS))
    for arm, sha in SHA.items():
        root = folder(arm)
        root.mkdir(exist_ok=True, parents=True)
        paths = [str(LAYERS), str(WEIGHTS)] + (["csrc"] if arm == "new" else [])
        with subprocess.Popen(["git", "-C", REPO, "archive", sha, "--", *paths], stdout=subprocess.PIPE) as child:
            with tarfile.open(fileobj=child.stdout, mode="r|") as archive:
                archive.extractall(root, filter="data")
            assert child.wait() == 0


def identity():
    root = folder()
    return dict(old=SHA["old"], new=SHA["new"], before=digest(folder("old")/ENTRY),
                after=digest(root/ENTRY), weights=digest(root/WEIGHTS), align=digest(root/ALIGN),
                act=digest(root/ACT), cuda=digest(root/GEMM),
                util=digest(root/"csrc/moe/moe_wna16_utils.h"), binary=digest(root/"int4_13321.so"))


def library():
    from experiments.pilot.common import load_py
    row, = read(RESULTS/"int4_build.csv")
    assert all(row[k] == v for k, v in identity().items())
    return load_py("int4_13321", folder()/"int4_13321.so")


def build():
    from torch.utils.cpp_extension import load
    start = time.perf_counter()
    extract()
    root = folder()
    (root/"bind.cpp").write_text(BIND)
    load("int4_13321", [str(root/n) for n in ("bind.cpp", ACT, ALIGN, GEMM)],
         extra_include_paths=[str(root/"csrc")], extra_cuda_cflags=[
             "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
             "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
             "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
         build_directory=str(root), verbose=True)
    write_csv(RESULTS/"int4_build.csv", [dict(elapsed_s=time.perf_counter()-start, **identity())])


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="")
    build()
