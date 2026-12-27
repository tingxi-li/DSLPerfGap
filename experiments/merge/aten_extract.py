"""K. Extract the pinned ATen forward paths and bind separate extension names."""
import re

GROUP="group_norm_kernel.cu"
LAYER="layer_norm_kernel.cu"
SOFT="SoftMax.cu"
FOLDER="aten/src/ATen/native/cuda"
SELECT={38557:"softmax",46170:"group",67977:"layer",70271:"masked",
        83971:"layer",107287:"layer",122970:"softmax",144679:"softmax"}
FILES={"group":GROUP,"layer":LAYER,"softmax":SOFT,"masked":SOFT}
HEADERS=("PersistentSoftmax.cuh","block_reduce.cuh","thread_constants.h")


def source_files(pr,src):
    direct=[FILES[SELECT[pr]],*(s for s in HEADERS if "<ATen/native/cuda/"+s+">" in src)]
    if SELECT[pr]=="layer":
        direct.append("SharedReduceOps.h")
    if 'AT_SKIP_BFLOAT16_IF_NOT_ROCM' in src:
        direct.append("Dispatch.h")
    return direct


def original_path(f):
    if f in ("SharedReduceOps.h","Dispatch.h"):
        return "aten/src/ATen/"+("native/" if f=="SharedReduceOps.h" else "")+f
    return FOLDER+"/"+f


def header(f,text):
    if f=="Dispatch.h":
        pos=index(text,"#if !defined(__HIP_PLATFORM_HCC__)\n#define AT_SKIP_BFLOAT16_IF_NOT_ROCM")
        return "legacy_skip.h",text[pos:text.index("#endif",pos)+6]+"\n"
    return original_path(f)[len("aten/src/"):],adapt(text)


def index(src,key):
    assert src.count(key)==1,key
    return src.index(key)


def end(src,key):
    return src.index("\n}",index(src,key))+2


def previous(src,key):
    k=src.rindex("\ntemplate",0,index(src,key))
    assert index(src,key)-k<125
    return k


def fragment(src,pr):
    op=SELECT[pr]
    if op in ("masked","softmax"):
        text=src[:end(src,"Tensor host_softmax(")]
        if op=="masked":
            start=index(src,"Tensor masked_softmax_cuda(")
            fallback=src[start:end(src,"Tensor masked_softmax_cuda(")]
            # The historical fallback enters public at::softmax. Port the
            # entry to this revision's own unmasked forward, keeping
            # logical_not and masked_fill on the common runtime.
            key="at::softmax("
            assert fallback.count(key)==1
            fallback=fallback.replace(key,"local_softmax(")
            text+="""
Tensor local_softmax(const Tensor& x, int64_t dim) {
  auto y = at::empty_like(x);
  return host_softmax<SoftMaxForwardEpilogue,false>(x,dim,false,y);
}
"""+fallback
        return text
    # Keep the definitions that the forward dispatch uses and its own
    # AT_DISPATCH. Omit the intervening derivative-only functions.
    family="LayerNorm" if op=="layer" else "GroupNorm"
    last=end(src,"void "+family+"KernelImpl(")
    cut=previous(src,"__global__ void Compute1dBackwardFusedParamsCUDAKernel(" if
                "void Compute1dBackwardFusedParamsCUDAKernel(" in src else
                "__global__ void ComputeInternalGradientsCUDAKernel(")
    link=next(k for k in ("void GroupNorm1dForward(","void launch_vectorized_layer_norm_kernel(",
                          "void "+family+"KernelImplInternal(") if k in src)
    start=previous(src,link)
    assert cut<start<last
    return src[:cut]+"\n"+src[start:last]


def adapt(text):
    text=text.replace("#include <THC/THCDeviceUtils.cuh>","#include <ATen/cuda/DeviceUtils.cuh>")
    for unused in ("THCTensorMathReduce.cuh","THCTensorSort.cuh","THCThrustAllocator.cuh"):
        text=text.replace("#include <THC/"+unused+">","")
    # Temporary views are retained by the iterator, as in the old API.
    text=text.replace(".add_input(",".add_owned_input(").replace(".add_output(",".add_owned_output(")
    return text.replace("#define TORCH_ASSERT_ONLY_METHOD_OPERATORS","").replace("DCHECK_EQ(","TORCH_DCHECK_EQ(")


def binding(pr,side):
    op=SELECT[pr]
    if op=="group":
        refs="y,mu,stdinv" if side=="new" else "&y,&mu,&stdinv"
        return """
  auto y=at::empty_like(x);
  const auto n=x.size(0), c=x.size(1), h=x.numel()/(n*c);
  auto mu=at::empty({n,g},x.options()), stdinv=at::empty_like(mu);
  const auto weight=w.numel()?w:at::Tensor();
  const auto bias=b.numel()?b:at::Tensor();
  GroupNormKernelImpl(x,weight,bias,n,c,h,g,eps,"""+refs+""");
  return {y,mu,stdinv};"""
    if op=="layer":
        return """
  auto y=at::empty_like(x);
  const auto n=x.size(-1), m=x.numel()/n;
  auto mu=at::empty({m},x.options().dtype(at::kFloat)), stdinv=at::empty_like(mu);
  const auto weight=w.numel()?w:at::Tensor();
  const auto bias=b.numel()?b:at::Tensor();
  LayerNormKernelImpl(x,weight,bias,m,n,eps,&y,&mu,&stdinv);
  return {y,mu,stdinv};"""
    if op=="masked":
        return "\n  return {masked_softmax_cuda(x,w)};"
    args="x,-1,false" if pr==38557 else "x,-1,false,at::empty_like(x)"
    return "\n  return {host_softmax<SoftMaxForwardEpilogue,false>("+args+")};"


def name(pr,side):
    assert side in ("old","new")
    return "study_k"+str(pr)+"_"+side


def compose(pr,side,text):
    region=fragment(text,pr)
    assert "namespace {" in region and "REGISTER_DISPATCH" not in region
    body=adapt(region)
    if 'AT_SKIP_BFLOAT16_IF_NOT_ROCM' in region:
        body='#include "legacy_skip.h"\n'+body
    close="}\n}" if "namespace at::native {" in body else "}\n}\n}"
    return """#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/DeviceUtils.cuh>
#include <torch/library.h>
"""+body+"""

std::vector<at::Tensor> study_forward(const at::Tensor& x, const at::Tensor& w,
    const at::Tensor& b, int64_t g, double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && w.is_cuda() && b.is_cuda());
"""+binding(pr,side)+"\n}\n"+close+"""

TORCH_LIBRARY("""+name(pr,side)+""", m) {
  m.def("run(Tensor x, Tensor w, Tensor b, int g, float eps) -> Tensor[]", &at::native::study_forward);
}
"""
