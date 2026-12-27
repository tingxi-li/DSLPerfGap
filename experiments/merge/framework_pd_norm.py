"""Paddle normalization bindings with historical path conditions."""
from .framework_build import Unit, imports, between, edit
from .framework_paddle import O, F, P, modern

LN_BASE="""
#define PADDLE_ENFORCE_LE_INT_MAX(x,...) fw_require((x)<=std::numeric_limits<int>::max())
#define CUDA_ARCH_FP16_SUPPORTED(a) (a>=530)
#define PD_CHECK(cond,...) fw_require(cond)
namespace phi {
using float16=half;
using bfloat16=nv_bfloat16;
using ::gpuStream_t;
}
"""

LN_CALL="""
const T* x_data=x;
const void* scale=q.scale;
const void* bias=q.bias;
const void* void_scale_data=q.scale;
const void* void_bias_data=q.bias;
T* y_data=y;
using U=float;
U* mean_data=static_cast<U*>(q.a);
U* var_data=static_cast<U*>(q.b);
using Context=phi::GPUContext;
Context dev_ctx{q};
const bool valid_scale=scale!=nullptr, valid_bias=bias!=nullptr;
constexpr bool is_scale_bias_same_dtype_with_x=true;
const int64_t feature_size=cols, batch_size=rows;
constexpr float epsilon=1.e-5f;
const bool FLAGS_use_fast_math=(q.flags&1)!=0;
const bool FLAGS_use_accuracy_compatible_kernel=false;
"""


def support(source):
    return edit(modern(),"template<class T> struct CudnnDataType {",
                "template<class T> struct CudnnDataType { using BatchNormParamType=float;")+LN_BASE


def aligned_lib(source,legacy=False):
    h=source((F if legacy else P+"funcs/")+"aligned_vector.h")
    return imports(h)+"\n"


def impl(pr,source):
    early=pr in (39167,43118,43226)
    h=source(O+"layer_norm_kernel.cu.h" if early else P+"funcs/layer_norm_impl.cu.h")
    defs=support(source)
    if "aligned_vector.h" in h:
        defs+=aligned_lib(source,legacy=(pr==39167))
    if "fake_quantize_functor.h" in h:
        quant=source(P+"funcs/fake_quantize_functor.h")
        defs+="namespace phi::funcs {\n"+between(quant,"template <typename T>\ninline HOSTDEVICE T roundWithTiesToEven(", "\n}")+"\n}\n}\n"
    i=h.index("namespace paddle {" if early else "namespace phi {")
    end=h.index("\n}",h.index("__global__ void LayerNormForward("))
    defs+=h[i:end]+"\n}\n}}\n"
    return defs


def layer(pr,side,source):
    raw=source(O+"layer_norm_op.cu" if pr==39167 else P+"gpu/layer_norm_kernel.cu")
    defs=impl(pr,source)
    ns="paddle::operators" if pr==39167 else "phi"
    call=LN_CALL
    if "void LaunchLayerNormKernel(" in raw:
        start=raw.index("namespace phi {")
        end=raw.index("#endif  // PADDLE_WITH_CUDA",start)
        defs+=raw[start:end]+"\n#endif\n}\n"
    if pr==50362:
        assert "bool(use_fast_math," in source("paddle/phi/core/flags.cc")
    if "LayerNormKernelDispatch(" in raw:
        return fast(pr,side,source,raw,defs,call)
    call+=between(raw,"#define PADDLE_LAUNCH_LAYERNORM_FWD(", "#undef PADDLE_LAUNCH_LAYERNORM_FWD")
    return Unit(defs,call,namespace=ns,dnn=True)



def rms(pr,side,source):
    raw=source(P+"gpu/rms_norm_cuda_kernel.h")
    cu=source(P+"gpu/rms_norm_cuda_kernel.cu")
    defs=support(source)
    if side=="old":
        assert 'cuda_rms_norm<T, Context>' in cu
        defs+=between(raw,"namespace phi {","template <typename T, typename U, typename V>\n__device__ void cuLoadWriteStridedInputs_")
        defs+=between(raw,"static cudaDeviceProp GetDevicePropImpl()","template <typename T, typename Context>\nvoid cuda_rms_norm(")+"\n}\n"
        call="HostApplyRMSNorm_<T,float,T>(y,static_cast<float*>(q.a),x,rows,cols,1.e-5,static_cast<T*>(q.scale),stream);"
    else:
        assert "bool(use_accuracy_compatible_kernel," in source("paddle/common/flags.cc")
        defs+=between(raw,"namespace phi {","//  Backward Kernels")+"\n}\n"
        call="""
using T_ACC=float;
const bool FLAGS_use_accuracy_compatible_kernel=false;
const T* x_data=x;
const T* scale_data=static_cast<T*>(q.scale);
T* y_data=y;
T_ACC* rstd_data=static_cast<T_ACC*>(q.a);
const double epsilon=1.e-5;
"""
        call+=between(raw,"  if (!FLAGS_use_accuracy_compatible_kernel && rows <= 1024","\n}\n")
    return Unit(defs,call,("float","nv_bfloat16"),namespace="phi",dnn=True)


LN_TYPES = """
#include <cuda.h>
#include <functional>
#include <unordered_map>
#define CUDNN_VERSION_MIN(a,b,c) ((CUDNN_MAJOR*10000+CUDNN_MINOR*100+CUDNN_PATCHLEVEL) >= ((a)*10000+(b)*100+(c)))
namespace phi {
constexpr bool FLAGS_use_accuracy_compatible_kernel=false;
enum class DataType { FLOAT16, BFLOAT16, FLOAT32 };
template<class T> struct CppTypeToDataType {
    static DataType Type() {
        return std::is_same<T,float>::value ? DataType::FLOAT32 :
          (std::is_same<T,half>::value ? DataType::FLOAT16 : DataType::BFLOAT16);
    }
};
struct Place {};
}
namespace paddle { using phi::DataType; }
"""

LN_SCRATCH="""
  size_t offset=(launch_params.workspace_bytes+511)/512*512;
  size_t bytes=launch_params.barrier_size*sizeof(int);
  fw_require(offset+bytes<=dev_ctx.q.workspace_bytes);
  params.workspace=dev_ctx.q.workspace;
  params.barrier=reinterpret_cast<int*>(static_cast<char*>(dev_ctx.q.workspace)+offset);
  if(bytes) fw_check(cudaMemsetAsync(params.barrier,0,bytes,stream));

"""


def fast(pr,side,source,raw,defs,call):
    path=P+"funcs/"
    defs+=LN_TYPES
    for file in ("fast_ln_v1.h", "fast_ln_v2_common.h", "fast_ln_v2_utils.h",
                 "fast_ln_v2_fwd_kernel.cu"):
        h=imports(source(path+file))
        if file.endswith(".cu"):
            h=edit(h,"using KernelTraits = KernelTraits<",
                   "using KernelTraits = ::phi::funcs::fast_ln_v2::KernelTraits<")
        defs+="\n"+h+"\n"
    impl=between(source(path+"fast_ln_v2.h"),"namespace phi {",
                 "template <typename T, typename Context>\nvoid LaunchNormBwd")
    old=between(impl,"  DenseTensor workspace = phi::Empty","  launcher(launch_params, false);")
    defs+=edit(impl,old,LN_SCRATCH)+"\n#endif\n}}}\n"
    if pr==78321 and side=="new":
        call=edit(call,"constexpr float epsilon=1.e-5f;","constexpr double epsilon=1.e-5;")
        assert "bool(use_accuracy_compatible_kernel," in source("paddle/common/flags.cc")
        defs+=between(source(P+"gpu/rms_norm_cuda_kernel.h"),"namespace phi {","//  Backward Kernels")+"\n}\n"
    defs+="\nnamespace phi {\n"+between(raw,"static inline LayerNormKernelVariant LayerNormKernelDispatch(", "\n}\n")+"\n}\n}\n"
    call=edit(call,"const void* scale=q.scale;\nconst void* bias=q.bias;","""
DenseTensor gamma{q.scale,{cols}}, beta{q.bias,{cols}};
const DenseTensor* scale=q.scale ? &gamma : nullptr;
const DenseTensor* bias=q.bias ? &beta : nullptr;
const auto x_dtype=CppTypeToDataType<T>::Type(), y_dtype=x_dtype, scale_bias_dtype=x_dtype;
Place place{};
""")
    call+=between(raw,"#define PADDLE_LAUNCH_LAYERNORM_FWD(", "#undef PADDLE_LAUNCH_LAYERNORM_FWD").replace("x.numel()","static_cast<int64_t>(cols)*rows")
    kinds=("float","half","nv_bfloat16") if pr==78321 else ("float","half")
    return Unit(defs,call,kinds,namespace="phi",dnn=True)


def fused(pr,side,source):
    if pr==65711:
        raw=source(P+"fusion/gpu/fused_layernorm_kernel.cu")
        s=between(raw,"#ifdef PADDLE_WITH_HIP\n#include <hip/hip_fp16.h>","}  // namespace\n\n")
        defs="#include <cuda.h>\n"+s+"\n}}}\n"
        # int8 output mode, with residual and a pre-normalization bias
        assert "SkipLoadAndStoreResidual<T> load(x_data," in raw
        call="""
fw_require(sizeof(T)*int64_t(rows)*cols<=q.workspace_bytes);
const T *residual=static_cast<const T*>(q.ids);
SkipLoadAndStoreResidual<T> load(x,residual+rows*cols,residual,static_cast<T*>(q.workspace),1.f,cols);
AffineQuantStore<int8_t,float,T,true,true> store(static_cast<int8_t*>(q.y),cols,
    static_cast<const float*>(q.scale),static_cast<const float*>(q.bias),.25f,0,127.f,-127.f);
fw_check(DispatchLayerNorm<decltype(load),decltype(store),float>(
    stream,load,store,rows,cols,1.e-5f,static_cast<float*>(q.a),static_cast<float*>(q.b)));
"""
        return Unit(defs,call,namespace="phi::fusion")
    assert pr==43226
    defs=impl(pr,source)
    common=source(O+"fused/fused_dropout_common.h")
    residual=source(O+"fused/fused_residual_dropout_bias.h")
    layer=source(O+"fused/fused_layernorm_residual_dropout_bias.h")
    defs+="""
#include <curand_kernel.h>
#include <climits>
// Activation is statically false in the selected historical kernel.
namespace phi::funcs {template<class T> struct ReluFunctor{
    __device__ T operator()(T x){return x>T(0)?x:T(0);}
};}
namespace paddle::operators {
"""
    defs+=between(common,"#define CACHE_LINE","\n/**")
    defs+=between(common,"template <int VecSize>\n__forceinline__ __device__ void RandVec","template <typename T>\ninline void SetZero")
    defs+=between(common,"template <typename T>\ninline __device__ T GetFactor","}  // namespace operators")
    defs+=between(residual,"template <typename T, typename MaskType, int VecSize, bool ComputeLayerNorm,", "\n}\n")+"\n}\n"
    s=between(layer,"#define LN_NUM_COLS","template <typename T, typename U, typename MaskType,")
    # Remove the inaccessible dropout-all branch. The sole binding has p=0 and is_test=true.
    s=edit(s,between(s,"  // dropout_prob == 1.0f","#define LAUNCH_FUSED_FAST_LN_KERNEL_BASE"),"")
    defs+=s+"\n}\n"
    call="""
fw_require(sizeof(T)*int64_t(rows)*cols<=q.workspace_bytes);
platform::CUDADeviceContext dev_ctx{q};
LaunchLayernormResidualDropoutBias<T,uint8_t,float,false>(
 rows,cols,0,0,0.f,1.e-5f,true,true,x,static_cast<const T*>(q.ids),nullptr,
 static_cast<const float*>(q.scale),static_cast<const float*>(q.bias),
 nullptr,static_cast<T*>(q.workspace),y,static_cast<float*>(q.a),static_cast<float*>(q.b),dev_ctx);
"""
    return Unit(defs,call,namespace="paddle::operators",dnn=True)
