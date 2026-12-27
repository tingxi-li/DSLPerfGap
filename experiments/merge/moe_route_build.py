"""A matching top-k routing operation for the pre-merge benchmark check."""
from pathlib import Path
import time
from experiments.pilot.assets import digest
from experiments.pilot.common import load_py
from .moe_build import folder
from .build import RESULTS
from .design import read
from .stats import write_csv


def route():
    row,=read(RESULTS/"moe_topk_build.csv")
    root=folder(29354)/"topk"
    so=Path((root/"so.txt").read_text().strip())
    assert digest(so)==row["binary"]
    return load_py("moe_route_29354",so)


if __name__=="__main__":
    from torch.utils.cpp_extension import load
    start=time.perf_counter()
    root=folder(29354)/"topk"
    root.mkdir(exist_ok=True)
    cpp=root/"ops.cpp"
    cpp.write_text("""#include <torch/extension.h>
void topk_softmax(torch::Tensor&,torch::Tensor&,torch::Tensor&,torch::Tensor&,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("topk_softmax",&topk_softmax);}
""")
    src=folder(29354)/"csrc/moe/topk_softmax_kernels.cu"
    mod=load("moe_route_29354",[str(cpp),str(src)],extra_include_paths=[str(folder(29354)/"csrc")],
             extra_cuda_cflags=["-O3","-DNDEBUG","--expt-relaxed-constexpr","--expt-extended-lambda",
                                "-U__CUDA_NO_HALF_CONVERSIONS__","-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                                "-U__CUDA_NO_HALF_OPERATORS__","-U__CUDA_NO_HALF2_OPERATORS__"],
             build_directory=str(root),verbose=True)
    (root/"so.txt").write_text(mod.__file__)
    write_csv(RESULTS/"moe_topk_build.csv",[dict(pr=29354,source=digest(src),binary=digest(Path(mod.__file__)),
                                                  elapsed_s=time.perf_counter()-start)])
