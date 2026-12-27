"""OneFlow forward adapters. Extract historical kernels at build time."""
from .framework_build import Unit, between, edit, imports
from .framework_frame import ATTEMPT

K = "oneflow/user/kernels/"
C = "oneflow/core/cuda/"
BASE = """
#include <cuda.h>
#define OF_CUDA_CHECK(x) fw_check(x)
#define UNIMPLEMENTED() throw -902
namespace oneflow {
struct DeviceCtx { cudaStream_t s; cudaStream_t cuda_stream() const {return s;} };
struct float16 { unsigned short raw; };
}
"""


def generate(pr, side, source):
    return globals()["bind_"+ATTEMPT[pr]](pr,side,source)


def bind_softmax(pr, side, source):
    raw = source(K+"softmax_kernel.cu")
    if pr==4977:
        defs = imports(source(C+"softmax.cuh"))
        call = between(raw.split("bool AlwaysComputeWhenAllOutputsEmpty")[0], "    cuda::softmax::DirectFetch<T> fetch" if side=="old" else
                       "    using ComputeType = typename cuda::softmax::DefaultComputeType<T>::type;",
                       "\n  }")
        call = edit(call, "ctx->device_ctx()->cuda_stream()", "stream")
        call = edit(edit(call, "in->dptr<T>()", "x"), "out->mut_dptr<T>()", "y")
    elif pr==4058 and side=="new":
        defs = between(raw, "namespace oneflow {", "template<typename T, int pack_size, int cols_per_thread, bool padding>\n__global__ void SoftmaxGradWarpImpl")+"\n}}\n"
        call = "DispatchSoftmax(stream,rows,cols,x,y);"
    else:
        cu = source("oneflow/core/device/cuda_util.h")
        limit = between(cu,"const int32_t kCudaMaxBlocksNum =", ";")
        defs = "namespace oneflow { "+limit+""";
template<class T> __device__ T GetMinVal() { return -std::numeric_limits<T>::max(); }
}
""" + between(raw,"namespace oneflow {","template<typename T>\n__global__ void SoftmaxGpuBackwardImpl")+"\n}}\n"
        call = """
        DeviceCtx ctx{stream};
        fw_require(IsForwardFusedKernelSupported<T>(cols));
        SoftmaxForwardGpu<T>(&ctx,rows,cols,x,y);"""
    return Unit(BASE+defs,call,namespace="oneflow")


CTX="""
namespace oneflow {
namespace user_op {
struct Tensor {
  void *p;
  template<class T> T* mut_dptr() const {return reinterpret_cast<T*>(p);}
};
}
namespace ep {
struct Stream : public DeviceCtx {
 template<class T> T* As(){ return this; }
};
using CudaStream=Stream;
}
}
"""
ARGS="""
ep::Stream s{{stream}};
user_op::Tensor a{q.a}, b{q.b};
auto gamma=static_cast<T*>(q.scale);
auto beta=static_cast<T*>(q.bias);
"""


def bind_layer(pr, side, source):
    raw = source(K+"layer_norm_gpu_kernel.cu")
    extra = "static_cast<T*>(q.workspace)," if pr==6842 else ""
    if pr==6842 and side=="old":
        cu = source("oneflow/core/device/cuda_util.h")
        limit = between(cu, "const int32_t kCudaMaxBlocksNum =", ";")
        defs = limit+";\n"+between(raw,"constexpr int64_t kLayerNormForwardGpuBlockSize", "template<>\nvoid LayerNormForwardGpu<float16>")
        defs += between(raw,"int GetForwardFusedKernelMinNormSize()", "template<>\nint GetForwardFusedKernelMaxActiveBlocks<float16>")
        defs += between(raw,"template<typename T>\nbool IsForwardFusedKernelSupported","}\n\n")+"}\n"
        call = "fw_require(IsForwardFusedKernelSupported<T>(cols,cols)); LayerNormForwardGpu<T>"
    else:
        defs = between(raw, "template<typename SRC, typename DST, bool do_scale, bool do_center>\nstruct AffineStore", "\n};")+"\n};\n"
        defs += between(raw,"template<typename T, bool do_scale, bool do_center>\nvoid LayerNormForwardGpu", "template<typename T>\nvoid DispatchLayerNormForwardGpu")
        call = "LayerNormForwardGpu<T,true,true>"
    support = "" if pr==6842 and side=="old" else imports(source(C+"layer_norm.cuh"))
    return Unit(BASE+CTX+support+"\nnamespace oneflow {\n"+defs+"\n}\n",
                ARGS+call+"(&s,rows,cols,1.e-5,x,gamma,beta,"+extra+"y,&a,&b);",namespace="oneflow")


def bind_group(pr, side, source):
    from .framework_frame import DATA
    links = ()
    extra = ""
    if side=="new":
        extra = "#include <cutlass/fast_math.h>\n"
        links = ("-I"+str(DATA/"cutlass/include"),)
    h = imports(source(C+"layer_norm.cuh"))
    raw = source(K+"group_norm_kernel.cu")
    defs = between(raw,"namespace oneflow {", "template<typename T>\nvoid DispatchGroupNormForwardGpu")+"\n}}\n"
    return Unit(BASE+CTX+extra+h+"\n"+defs,ARGS+"""
    fw_require(cols % q.groups == 0);
    GroupNormForwardGpu<T,true>(&s,rows*q.groups,cols/q.groups*q.inner,cols,q.inner,
                               1.e-5,x,gamma,beta,y,&a,&b,q.mode==0);""",
                namespace="oneflow",links=links)



def util(source):
    cu = source("oneflow/core/device/cuda_util.h")
    spec = between(cu,"#define CUDA_1D_KERNEL_LOOP(i, n)","// 48KB")
    spec += between(cu, "const int32_t kCudaMaxSharedMemoryByteSize", ";")+";\n"
    tag = "int32_t" if "inline int32_t BlocksNum4ThreadsNum" in cu else "int64_t"
    spec += between(cu, "inline "+tag+" BlocksNum4ThreadsNum(", "\n}")+"\n}\n"
    return BASE+CTX+"""
#define OF_DEVICE_FUNC __host__ __device__
#define CHECK_GT(x,y) fw_require((x)>(y))
namespace oneflow {
template<typename T> OF_DEVICE_FUNC constexpr T GetMaxVal(){ return std::numeric_limits<T>::max(); }
enum class DeviceType {kCUDA};
struct Shape {
  int64_t v[3];
  int64_t At(int i) const {return v[i];}
  int64_t elem_cnt() const {return v[0]*v[1]*v[2];}
};
"""+spec+"}\n"


def bind_gather(pr, side, source):
    defs = util(source)
    if side=="new":
        defs += imports(source("oneflow/core/common/nd_index_offset_helper.h"))
    raw = source(K+"gather_kernel_util.cu")
    defs += """
namespace oneflow {
template<DeviceType,typename T, typename K> struct GatherKernelUtilImpl;
}
"""
    defs += between(raw,"namespace oneflow {", "template<typename K>\nstruct GatherKernelUtilImpl" if side=="old" else "#define INITIATE_GATHER_KERNEL_UTIL")+"\n}\n"
    return Unit(defs, """
ep::Stream s{{stream}};
Shape shape{{rows,cols,q.inner}};
GatherKernelUtilImpl<DeviceType::kCUDA,T,int32_t>::Forward(&s,static_cast<const int32_t*>(q.ids),
                                                           q.k,x,shape,y,0);
""",namespace="oneflow")


def bind_segment(pr, side, source):
    defs = util(source)
    defs = edit(defs, "struct Stream : public DeviceCtx {", """struct Stream : public DeviceCtx {
cudaDeviceProp device_properties() const {
  int d; cudaDeviceProp p; fw_check(cudaGetDevice(&d)); fw_check(cudaGetDeviceProperties(&p,d)); return p;
}""")
    defs += imports(source("oneflow/core/common/nd_index_offset_helper.h"))
    defs += imports(source(C+"atomic.cuh"))
    defs += """
namespace oneflow {
template<DeviceType, typename T, typename K, typename U> struct UnsortedSegmentSumKernelUtil;
}
"""
    assert "Memset<device_type>(ctx->stream(), out->mut_dptr(), 0," in source(K+"unsorted_segment_sum_kernel.cpp")
    raw = source(K+"unsorted_segment_sum_kernel_util.cu")
    defs += between(raw, "namespace oneflow {","template<typename K>\nstruct UnsortedSegmentSumKernelUtil")+"\n}\n"
    return Unit(defs, """
ep::Stream s{{stream}};
fw_check(cudaMemsetAsync(y,0,static_cast<size_t>(rows)*q.k*q.inner*sizeof(T),stream));
UnsortedSegmentSumKernelUtil<DeviceType::kCUDA,T,int32_t,T>::UnsortedSegmentSum(
    &s, static_cast<int32_t*>(q.ids), x, cols, q.k, rows, q.inner, 0, y);
""",types=("float",),namespace="oneflow")


def bind_prelu(pr, side, source):
    defs = util(source)
    raw = source(K+"prelu_kernel.cu")
    init = """
int nelem = rows*cols*q.inner;
const T* alpha=static_cast<const T*>(q.scale);
int nas = (q.mode==0?1:cols);
"""
    if pr==3987 and side=="old":
        return prelu_broadcast(source,defs,raw,init)
    if pr==6869 and side=="new":
        defs += imports(source(C+"elementwise.cuh"))+"\nnamespace oneflow {\n"
        defs += between(raw,"template<typename T>\nstruct PreluForwardSingleAlphaFunctor", "template<typename T, typename IndexType, int pack_size, bool tail>")
        defs += between(raw,"template<typename T>\n__global__ void BroadcastPReluMultiAlphaNaiveForwardGpu", "template<typename T>\n__global__ void BroadcastPReluMultiAlphaNaiveBackwardGpu")
        defs += between(raw,"constexpr int32_t kBlockSize = 256;", "template<typename T, typename IndexType, int32_t pack_size>\nvoid DispatchPreluBackwardPackSize")+"\n}\n"
        call = """
ep::Stream s{{stream}};
if(nas==1){
 fw_check(cuda::elementwise::UnaryWithFactory(PreluForwardSingleAlphaPtrFunctor<T>(alpha),
                                             nelem,y,static_cast<const T*>(x),stream));
} else {
 DispatchPreluForwardIndex<T>(&s,nelem,nas,q.inner,x,alpha,y);
}"""
    else:
        name = ("Broadcast" if pr==3987 else "")+"PReluForwardGpu"
        defs += "\nnamespace oneflow {\n"+between(raw, "template<typename T>\n__global__ void "+name+"(", "\n}")+"\n}\n}\n"
        inner = "(nas==1 ? 1 : q.inner)" if pr==3987 else "q.inner"
        call = name+"<T><<<BlocksNum4ThreadsNum(nelem),kCudaThreadsNumPerBlock,0,stream>>>(nelem,nas,"+inner+",x,alpha,y);"
    return Unit(defs,init+call,("float",),namespace="oneflow")



def bind_topk(pr, side, source):
    radix = source(K+"radix_sort_top_k_kernel.cu")
    heap = source(K+"heap_selection_top_k_kernel.cu")
    limit = 128 if side=="old" else 32
    assert (f'("k") > {limit})' in radix and f'("k") <= {limit})' in heap)
    defs = util(source)+"""
#define CHECK_LE(x,y) fw_require((x)<=(y))
#define CHECK_GE(x,y) fw_require((x)>=(y))
#define OF_DISALLOW_COPY_AND_MOVE(t)
namespace oneflow {
template<class T> T GetZeroVal(){ return T(0); }
template<class T> T GetOneVal(){ return T(1); }
template<class T> T GetMinVal(){ return -std::numeric_limits<T>::max(); }
using ShapeView=Shape;
inline int64_t GetCudaAlignedSize(int64_t b){return (b+511)/512*512;}
}
"""
    defs += imports(source(K+"radix_sort.cuh"))
    defs += between(heap,"namespace oneflow {", "template<typename T>\nclass GpuHeapSelectionTopKKernel")+"\n}\n"
    defs += between(radix,"namespace oneflow {", "template<typename T>\nclass GpuRadixSortTopKKernel")+"\n}\n"
    small = between(heap, "    const int64_t heap_size = PowOf2Ceil(k,", "\n  }")
    large = between(radix,"    InitializeIndices<<<", "\n  }")
    call = """
const int64_t k=q.k, instance_num=rows, instance_size=cols, elem_cnt=rows*cols;
fw_require(k>=1 && k<=cols);
auto *out_ptr=static_cast<int64_t*>(q.a);
if (k<="""+str(limit)+") {\n"+small+"""
} else {
    ShapeView tmp{{rows,cols,1}};
    TmpBufferManager<T> buf_manager(q.workspace_bytes,q.workspace,tmp);
"""+large+"\n}\n"
    call = edit(call,"ctx->stream()->As<ep::CudaStream>()->cuda_stream()","stream",4)
    call = edit(edit(call,"out->mut_dptr<int64_t>()","out_ptr",2),"in->dptr<T>()","x",2)
    return Unit(defs,call,("float",),namespace="oneflow")


def prelu_broadcast(source,defs,raw,init):
    # Materialize the parent's explicit BroadcastIdentity. Preserve its own grid cap.
    root = "oneflow/core/ndarray/"
    def nd(name):
        return source(root+name)
    util_h=source("oneflow/core/device/cuda_util.h")
    util_c=source("oneflow/core/device/cuda_util.cpp")
    util=source("oneflow/core/common/util.h")
    dims=between(util,"#define DIM_SEQ ","#define BOOL_SEQ")
    assert dims.count("OF_PP_MAKE_TUPLE_SEQ(")==6
    defs+="""
#define GET_SEQ(i) i
#define OF_PP_FOR_EACH_TUPLE(m,i) REPEAT(m,i)
#define REPEAT(m,i) REPEAT_##i(m)
#define REPEAT_0(m) m(0)
#define REPEAT_1(m) REPEAT_0(m) m(1)
#define REPEAT_2(m) REPEAT_1(m) m(2)
#define REPEAT_3(m) REPEAT_2(m) m(3)
#define REPEAT_4(m) REPEAT_3(m) m(4)
#define REPEAT_5(m) REPEAT_4(m) m(5)
#define OF_PP_SEQ_SIZE(x) 6
#define ALWAYS_INLINE __forceinline__
#define CHECK_EQ(a,b) fw_require((a)==(b))
#define CHECK(a) fw_require(a)
#define FOR_RANGE(type,i,b,e) for(type i=(b), __end=(e); i<__end; ++i)
namespace oneflow {
using DimVector=std::vector<int64_t>;
struct ShapeView;
"""
    defs += between(nd("xpu_util.h"),"#define XPU_1D_KERNEL_LOOP(i, n) CUDA", "\n")+"\n"
    grid = between(util_c,"int32_t GetSMCudaMaxBlocksNum()", "\n}")+"\n}\n"
    grid = edit(grid,"const auto& global_device_prop = *Global<cudaDeviceProp>::Get();",
                "int device; cudaDeviceProp global_device_prop; fw_check(cudaGetDevice(&device)); fw_check(cudaGetDeviceProperties(&global_device_prop,device));")
    defs += grid+between(util_h,"inline int32_t SMBlocksNum4ThreadsNum","size_t GetAvailableGpuMemSize")+"\n}\n"
    shape = imports(nd("xpu_shape.h"))
    shape = edit(shape,between(shape,"  std::string ToString()", "\n"), "")
    defs += shape
    cpp = nd("xpu_shape.cpp")
    defs += "\nnamespace oneflow {\nOF_DEVICE_FUNC "+between(cpp,"XpuShape::XpuShape(const int64_t dim[]", "XpuShape::XpuShape(const Shape&")
    defs += between(cpp,"void SimplifyBroadcastShapes(const XpuShape& y, const XpuShape& b,", "")
    defs += imports(nd("xpu_ndarray_base.h"))
    var = imports(nd("xpu_var_ndarray.h"))
    defs += edit(var,between(var,"  XpuVarNdarray(const Blob* blob","  ~XpuVarNdarray"), "")
    defs += imports(nd("xpu_broadcast_ndarray.h"))+imports(nd("xpu_unary_func_ndarray.h"))
    defs += "\nnamespace oneflow {\n"+between(nd("unary_func.h"),"template<typename T>\nstruct UnaryFuncIdentity", "template<typename T>\nstruct UnaryFuncNegative")
    defs += between(nd("ndarray_apply_broadcast_unary_core.h"),"template<typename T, int NDIMS, template<typename> class unary_func>\nstruct NdarrayApplyBroadcastUnaryCore final", "}  // namespace")
    defs += between(nd("ndarray_apply_broadcast_unary_core.cu"),"template<typename T, int NDIMS, template<typename> class unary_func>\n__global__", "}  // namespace")
    defs += between(raw, "template<typename T>\n__global__ void PReluForwardGpu(", "\n}")+"\n}\n}\n"
    call = init+"""
DeviceCtx ctx{stream};
T* temp=static_cast<T*>(q.workspace);
int64_t xs[3]={rows,cols,q.inner}, as[3]={1,nas,1};
DimVector dst,src;
SimplifyBroadcastShapes(XpuShape(xs,3),XpuShape(as,3),&dst,&src);
XpuVarNdarray<T> d(XpuShape(dst.data(),dst.size()),temp);
XpuVarNdarray<const T> v(XpuShape(src.data(),src.size()),alpha);
switch(dst.size()){
case 1: RUN_CUDA_KERNEL((GpuBroadcastUnaryFunc<T,1,UnaryFuncIdentity>), &ctx, nelem, d, v); break;
case 2: RUN_CUDA_KERNEL((GpuBroadcastUnaryFunc<T,2,UnaryFuncIdentity>), &ctx, nelem, d, v); break;
case 3: RUN_CUDA_KERNEL((GpuBroadcastUnaryFunc<T,3,UnaryFuncIdentity>), &ctx, nelem, d, v); break;
default: throw -904;
}
RUN_CUDA_KERNEL((PReluForwardGpu<T>), &ctx, nelem, nelem, x, temp, y);
"""
    return Unit(defs,call,("float",),namespace="oneflow")
