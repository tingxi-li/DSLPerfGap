"""Build the 3D FlashInfer comparison used by SGLang's public benchmark."""
import ast
import os
from pathlib import Path
import re
import subprocess

from experiments.pilot.assets import digest, ENTRIES
from .build import RESULTS, CACHE, entries
from .fi_build import FLAGS, prepare, folder
from .native_build import GIT
from .stats import write_csv

SG = "cc410a1088355ecfaa71d2b5134ddcfc73e2b8ac"
FI = "cc1a362ff936f4803835d0ca87d3cab3e726528f"
SRC = "python/sglang/multimodal_gen/runtime/layers/triton_ops.py"
WORK = CACHE/"binding"
NAME = "rms_17305"


def source(path):
    return subprocess.check_output(["git", "-C", GIT/"sglang", "show", SG+":"+path], text=True)


def kernel_body(text):
    names = ("_rms_norm_tiled_onepass", "triton_one_pass_rms_norm")
    bodies = []
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            bodies.append(ast.dump(node))
    assert len(bodies) == 2
    return bodies


def build():
    from tvm_ffi import cpp
    assert "flashinfer_python==0.6.1" in source("python/pyproject.toml")
    target = ENTRIES/entries()[82]/"target.py"
    assert kernel_body(source(SRC)) == kernel_body(target.read_text())
    WORK.mkdir(exist_ok=True, parents=True)
    prepare(FI)
    base = folder(FI)
    unit = base/"csrc/norm.cu"
    region = re.search(r"^void rmsnorm\(.*?^\}", unit.read_text(), re.S | re.M)[0]
    text = ('#include <flashinfer/norm.cuh>'+'\n#include "tvm_ffi_utils.h"\n'
            'using namespace flashinfer;\n'+region+
            '\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm, rmsnorm);\n')
    file = WORK/"rms.cu"
    if not file.is_file() or file.read_text() != text:
        file.write_text(text)
    flags = [*FLAGS, "-DENABLE_BF16", "-DENABLE_FP8"]
    os.environ["TVM_FFI_CUDA_ARCH_LIST"] = os.environ["TORCH_CUDA_ARCH_LIST"]
    so = cpp.build(NAME, sources=[str(file)], extra_include_paths=[str(base/x) for x in ("include", "csrc")],
                   extra_cuda_cflags=flags, build_directory=str(WORK))
    (WORK/"so.txt").write_text(str(so))
    row = dict(flashinfer=FI, sglang=SG, target=digest(target), original=digest(unit),
               header=digest(base/"include/flashinfer/norm.cuh"), unit=digest(file),
               binary=digest(Path(so)))
    write_csv(RESULTS/"binding_build.csv", [row])
    print(row)


if __name__ == "__main__":
    build()
