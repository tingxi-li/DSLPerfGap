"""L. Pinned forward paths in indexing, scan, depthwise and triangular ops."""
from .aten_extract import FOLDER,end,index,previous

SELECT={43354:"repeat",97090:"histc",103314:"cumsum",115013:"triangle",
        125362:"depthwise",151917:"gather",152380:"select"}
FILES={"repeat":"Repeat.cu","histc":"SummaryOps.cu","cumsum":"ScanUtils.cuh",
       "triangle":"TriangularOps.cu","depthwise":"DepthwiseConv2d.cu",
       "gather":"ScatterGatherKernel.cu","select":"Indexing.cu"}
SOURCE={"repeat":["Repeat.h"],"histc":["Atomic.cuh","CUDAApplyUtils.cuh"],
        "cumsum":["CumsumKernel.cu"],"depthwise":["KernelUtils.h"],
        "gather":["Loops.cuh","MemoryAccess.cuh"]}


def original_path(f):
    if f in ("Atomic.cuh","CUDAApplyUtils.cuh","KernelUtils.h"):
        return "aten/src/ATen/cuda/"+("detail/" if f=="KernelUtils.h" else "")+f
    if f=="Repeat.h":
        return "aten/src/ATen/native/"+f
    return FOLDER+"/"+f


def source_files(pr,side):
    op=SELECT[pr]
    names=[FILES[op],*SOURCE.get(op,[])]
    if op=="gather" and side=="new":
        names.extend(["IndexKernelUtils.cu","IndexKernelUtils.h"])
    return names


def fragment(src,pr):
    op=SELECT[pr]
    if op=="repeat":
        return src[:index(src,"namespace at { namespace native {")]
    if op=="depthwise":
        cut=previous(src,"__global__ void conv_depthwise2d_backward_kernel(")
        begin=index(src,"void conv_depthwise2d_forward_out(")
        return src[:cut]+"\n"+src[begin:end(src,"void conv_depthwise2d_forward_out(")]
    if op=="triangle":
        return src[:index(src,"TORCH_IMPL_FUNC(tril_cuda)")]
    if op=="histc":
        return src[:index(src,"} // namespace cuda")]
    if op=="cumsum":
        return src[:end(src,"void scan_innermost_dim(")]+"\n}}\n"
    if op=="gather":
        return src[:index(src,"void scatter_cuda_kernel(")]
    assert op=="select"
    prefix=src[:end(src,"constexpr uint64_t getDefaultMaxThreadsPerBlock(")]
    first=previous(src,"bool indexShouldBeMajor(")
    middle=src[first:end(src,"bool indexShouldBeMajor(")]
    region=src[index(src,"namespace {\n// We prefer this kernel to avoid reloading"):index(src,"Tensor& index_select_out_cuda(")]
    return prefix+"\n}\nnamespace at::native {\n"+middle+"\n"+region


def exported(pr,side):
    assert side in ("old","new")
    return "study_l"+str(pr)+"_"+side


CLOSE={"depthwise":"}\n}", "triangle":"}", "repeat":"", "histc":"}\n}",
       "gather":"}", "cumsum":"", "select":"}"}
CALLS={
    "depthwise":"""
  int kw=a.size(-1), kh=a.size(-2);
  at::native::conv_depthwise2d_forward_out(x,y,a,at::Tensor(),kw,kh,p[0],p[0],p[1],p[1],p[2],p[2]);""",
    "triangle":"""
  const auto& input=p[2]?y:x;
  if (p[0]) at::native::triu_tril_cuda_template<true>(y,input,p[1],"triu");
  else at::native::triu_tril_cuda_template<false>(y,input,p[1],"tril");""",
    "histc":"""
  y.zero_();
  bool ok=at::cuda::CUDA_tensor_histogram<float,float,false>(y,x,at::Tensor(),y.numel(),0.f,1.f);
  TORCH_CHECK(ok);""",
    "repeat":"""
  ::compute_cuda(x.data_ptr<int64_t>(),a.data_ptr<int64_t>(),y.data_ptr<int64_t>(),x.numel());""",
    "select":"""
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"index_select", [&] {
    at::native::index_select_out_cuda_impl<scalar_t>(y,x,0,a);
  });""",
    "gather":"""
  at::native::gather_cuda_kernel(y,x,p[0],a);""",
    "cumsum":"""
  TORCH_CHECK(x.dim()==2 && x.size(0)>1 && x.is_contiguous() && y.is_contiguous());
  at::native::scan_innermost_dim<float>(x,y,0.f,std::plus<float>());""",
}


def compose(pr,side,raw):
    op=SELECT[pr]
    region=fragment(raw[FILES[op]].decode(),pr)
    assert "REGISTER_DISPATCH" not in region
    body=region.replace("#define TORCH_ASSERT_ONLY_METHOD_OPERATORS","")
    body=body.replace("#include <ATen/native/Repeat.h>","")
    body=body.replace("#include <ATen/cuda/cub.cuh>","")
    body+="\n"+CLOSE[op]+"\n"
    if "IndexKernelUtils.cu" in raw:
        body+=raw["IndexKernelUtils.cu"].decode()+"\n"
    if op=="cumsum":
        assert "std::plus<scalar_t>()" in raw["CumsumKernel.cu"].decode()
    return """#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/DeviceUtils.cuh>
#include <torch/library.h>
"""+body+"""
static void study_forward(at::Tensor y, const at::Tensor& x, const at::Tensor& a,
                           at::IntArrayRef p) {
  TORCH_CHECK(x.is_cuda() && a.is_cuda() && y.is_cuda());
"""+CALLS[op]+"""
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
TORCH_LIBRARY("""+exported(pr,side)+""", m) {
  m.def("run(Tensor(a!) y, Tensor x, Tensor a, int[] p) -> ()",&study_forward);
}
"""


def headers(pr,raw):
    return {original_path(f)[len("aten/src/"):]:v.decode() for f,v in raw.items()
            if f not in (FILES[SELECT[pr]],"Repeat.h","IndexKernelUtils.cu","CumsumKernel.cu")}
