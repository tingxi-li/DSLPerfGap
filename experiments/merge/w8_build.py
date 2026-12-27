"""Extract vLLM's unchanged SM80 symmetric INT8 path at PR #20331."""
import ast
import json
from pathlib import Path
import subprocess

from experiments.pilot.assets import digest
from .native_build import ROOT, GIT, git, records, OPTIONS, save, sha
from .build import RESULTS
from .stats import write_csv

FOLDER = ROOT/"scaled_mm_fixed"
GEMM = "csrc/quantization/cutlass_w8a8/scaled_mm_c2x.cu"
HEADERS = ("core/math.hpp", "cutlass_extensions/common.hpp",
           "cutlass_extensions/epilogue/broadcast_load_epilogue_c2x.hpp",
           "cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp",
           "quantization/cutlass_w8a8/scaled_mm_c2x.cuh",
           "quantization/cutlass_w8a8/scaled_mm_c2x_sm80_dispatch.cuh")
METHOD = "vllm/model_executor/layers/quantization/kernels/scaled_mm/cutlass.py"
OPS = "vllm/_custom_ops.py"
TAG = "nx_w8_fixed"
CUTLASS = "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"  # v3.9.2


def extract(sha1):
    def show(name):
        return git("vllm", "show", sha1+":"+name)
    cu = show(GEMM)
    src = cu.splitlines(keepends=True)
    subset = "".join(src[i-1] for i in (1, 2, 3, 5, 7, 11, 13, *range(75, 110)))
    assert "void cutlass_scaled_mm_sm80(" in subset
    headers = {path: show("csrc/"+path) for path in HEADERS}
    def function(text, name):
        n, = [s for s in ast.walk(ast.parse(text)) if isinstance(s, ast.FunctionDef) and s.name == name]
        return ast.get_source_segment(text,n)
    method = function(show(METHOD), "apply_weights")
    py = show(OPS)
    helpers = "\n\n".join(function(py,f) for f in ("cutlass_scaled_mm", "scaled_int8_quant"))
    assert 'set(CUTLASS_REVISION "v3.9.2"' in show("CMakeLists.txt")
    return subset, headers, method, helpers, sha(cu)


def build():
    from torch.utils.cpp_extension import load
    assert git("cutlass","rev-parse","HEAD").strip() == CUTLASS
    assert not git("cutlass","status","--porcelain","--","include")
    before, after = [extract(records()[20331][side]) for side in ("before","after")]
    assert before == after
    cu, headers, method, helpers, source = before
    for path, content in headers.items():
        save(FOLDER/"csrc"/path,content)
    save(FOLDER/GEMM,cu)
    save(FOLDER/"method.py",method)
    save(FOLDER/"ops.py",helpers)
    bind = """#include <torch/extension.h>
using T = at::Tensor;
void cutlass_scaled_mm_sm80(T&, T const&, T const&, T const&, T const&, std::optional<T> const&);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &cutlass_scaled_mm_sm80); }
"""
    save(FOLDER/"bindings.cpp",bind)
    so = load(TAG, [str(FOLDER/f) for f in ("bindings.cpp",GEMM)],
              extra_include_paths=[str(FOLDER/"csrc"),str(GIT/"cutlass/include")],
              extra_cuda_cflags=OPTIONS, build_directory=str(FOLDER), verbose=True).__file__
    save(FOLDER/"so.txt",str(so))
    write_csv(RESULTS/"w8_build.csv", [dict(pr=20331, original=source, cu=sha(cu), method=sha(method),
            helpers=sha(helpers), binding=sha(bind), cutlass=CUTLASS, binary=digest(Path(so)),
            headers=json.dumps({k:sha(v) for k,v in headers.items()},sort_keys=True))])


if __name__ == "__main__":
    build()
