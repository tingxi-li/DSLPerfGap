"""Extract the original FP32 launch and suffix bodies as independent controls."""
from .build import RESULTS, CACHE
from .design import read
from .nms_source import bindings,digest
from .nms_build import mutate, OPTIONS
from .stats import write_csv

STAGE=CACHE/"nms"/"fragments"
MASKS=("divide","skip","multiply","skip_mul","common")
SUFFIX=("host","device")


def section(code, start, end):
    assert code.count(start)==code.count(end)==1
    a,b=code.index(start),code.index(end)
    assert a<b
    return code[a:b]


def generate():
    original, _ = bindings()
    all_kernels = mutate(original)
    src = """#include <ATen/ATen.h>
#include <ATen/AccumulateType.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAApplyUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <vector>
#include "cuda_helpers.h"

static void check_data(const at::Tensor& dets, const at::Tensor& mask) {
    TORCH_CHECK(dets.is_cuda() && mask.device()==dets.device());
    TORCH_CHECK(dets.scalar_type()==at::kFloat && dets.is_contiguous());
    TORCH_CHECK(dets.dim()==2 && dets.size(1)==4 && dets.size(0)>0 && dets.size(0)<=200000);
    TORCH_CHECK(mask.scalar_type()==at::kLong && mask.is_contiguous() &&
                mask.numel()==dets.size(0)*((dets.size(0)+63)/64));
}
"""
    defs,regs=[],[]
    for name in MASKS:
        key = "device" if name=="common" else name
        body = all_kernels[key][0]
        if name=="common":
            start="namespace {\n"
            stop="__global__ static void gather_keep_from_mask"
            part=section(body, start,stop).split(start,1)[1]
            assert part==section(original["host"][0],start,"at::Tensor nms_kernel(").split(start,1)[1]
            fun="nms_kernel_impl"
        else:
            part=section(body,"int const threadsPerBlock =","at::Tensor nms_cuda(")
            fun="nms_kernel"
        src+=f"\nnamespace m_{name} {{\nusing namespace vision::ops;\n"+part+"""
void fill(const at::Tensor& dets, at::Tensor mask, double threshold) {
  check_data(dets,mask);
  at::cuda::CUDAGuard guard(dets.device());
  int n=dets.size(0);
  int cols=(n+63)/64;
  auto stream=at::cuda::getCurrentCUDAStream();
  """+fun+"""<float><<<dim3(cols,cols),dim3(64),0,stream>>>(
      n, static_cast<float>(threshold), dets.data_ptr<float>(),
      reinterpret_cast<unsigned long long*>(mask.data_ptr<int64_t>()));
  AT_CUDA_CHECK(cudaGetLastError());
}
}
"""
        defs.append(f'm.def("{name}(Tensor dets, Tensor(a!) mask, float threshold) -> ()");')
        regs.append(f'm.impl("{name}",TORCH_FN(m_{name}::fill));')
    new=all_kernels["device"][0]
    src+="\nnamespace m_tail {\nusing namespace vision::ops;\nconstexpr int threadsPerBlock=64;\n"
    src+=section(new, "__global__ static void gather_keep_from_mask", "at::Tensor nms_kernel(")
    for key in SUFFIX:
        body=all_kernels[key][0]
        suffix=section(body, "  at::Tensor mask_cpu =" if key=="host" else "  at::Tensor keep =",
                       "} // namespace\n\nTORCH_LIBRARY_IMPL(")
        assert suffix.rstrip().endswith("}")
        src+=f"\nat::Tensor {key}"+"""(const at::Tensor& dets, const at::Tensor& order_t, const at::Tensor& mask) {
  check_data(dets,mask);
  TORCH_CHECK(order_t.is_contiguous() && order_t.device()==dets.device() &&
    order_t.scalar_type()==at::kLong && order_t.dim()==1 && order_t.numel()==dets.size(0));
  at::cuda::CUDAGuard guard(dets.device());
  int dets_num=dets.size(0);
  const int col_blocks=ceil_div(dets_num,threadsPerBlock);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream();
"""+suffix
        defs.append(f'm.def("{key}(Tensor dets, Tensor order, Tensor mask) -> Tensor");')
        regs.append(f'm.impl("{key}",TORCH_FN(m_tail::{key}));')
    src+="\n}\nTORCH_LIBRARY(merge_nms_parts,m){\n"+"\n".join(defs)
    src+="\n}\nTORCH_LIBRARY_IMPL(merge_nms_parts, CUDA, m){\n"+"\n".join(regs)+"\n}\n"
    return src, all_kernels["device"][1]


def build():
    from torch.utils.cpp_extension import load
    src,header=generate()
    STAGE.mkdir(exist_ok=True,parents=True)
    path=STAGE/"parts.cu"
    path.write_text(src)
    (STAGE/"cuda_helpers.h").write_text(header)
    load(name="nms_fragments",sources=[str(path)],extra_cuda_cflags=list(OPTIONS),
         extra_cflags=list(OPTIONS),build_directory=str(STAGE),is_python_module=False,verbose=True)
    key=digest((STAGE/"nms_fragments.so").read_bytes())
    write_csv(RESULTS/"nms_parts.csv",[dict(lib=key,generated=digest(src),header=digest(header))])


def library():
    import torch
    r,=read(RESULTS/"nms_parts.csv")
    lib=STAGE/"nms_fragments.so"
    src,header=generate()
    assert digest(lib.read_bytes())==r["lib"] and digest(header)==r["header"] and digest(src)==r["generated"]
    torch.ops.load_library(str(lib))
    return torch.ops.merge_nms_parts,r


if __name__=="__main__":
    build()
