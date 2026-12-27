"""Bind selected Paddle operator paths from first-parent and merge sources."""
import re
from .framework_build import Unit, between, edit, imports
from .framework_frame import ATTEMPT, DATA

O = "paddle/fluid/operators/"
P = "paddle/phi/kernels/"
F = "paddle/fluid/platform/"

BASE = """
#include <cuda.h>
#define PADDLE_WITH_CUDA 1
#define HOSTDEVICE __host__ __device__
using gpuStream_t=cudaStream_t;
namespace paddle {
namespace platform {
using float16=half;
using bfloat16=nv_bfloat16;
template<class T>
__device__ __forceinline__ T CudaShuffleXorSync(unsigned mask,T val,int lane) {
  return __shfl_xor_sync(mask,val,lane);
}
template<class T>
__device__ __forceinline__ T CudaShuffleDownSync(unsigned mask,T val,int delta,int width=32) {
  return __shfl_down_sync(mask,val,delta,width);
}
}
namespace framework {
using DDim=std::vector<int>;
struct Tensor {
 void *p;
 DDim d;
 DDim dims() const {return d;}
 int64_t numel() const {return std::accumulate(d.begin(),d.end(),int64_t(1),std::multiplies<int64_t>());}
 template<class T> const T* data() const {return static_cast<T*>(p);}
 template<class T> T* data() {return static_cast<T*>(p);}
 template<class T> T* mutable_data(int) {return data<T>();}
};
}
namespace operators {
using DDim=framework::DDim;
namespace details {
template<typename T> struct MPTypeTrait {using Type=typename std::conditional<std::is_same<T,double>::value,double,float>::type;};
}
inline int CanonicalAxis(int axis,int rank) { return axis<0?axis+rank:axis; }
inline int SizeToAxis(int axis,const DDim& d) {return std::accumulate(d.begin(),d.begin()+axis,1,std::multiplies<int>());}
}
}
namespace phi {
using DenseTensor=paddle::framework::Tensor;
using DDim=paddle::framework::DDim;
namespace dtype {
using float16=half;
using bfloat16=nv_bfloat16;
}
namespace funcs {
using paddle::operators::CanonicalAxis;
using paddle::operators::SizeToAxis;
}
namespace kps {}
}
"""
DNN = """
inline void fw_dnn(cudnnStatus_t status) {
  if (status!=CUDNN_STATUS_SUCCESS) throw -1000-static_cast<int>(status);
}
#define PADDLE_ENFORCE_CUDA_SUCCESS(x) fw_dnn(x)
#define PADDLE_ENFORCE_GPU_SUCCESS(x) fw_dnn(x)
namespace paddle {
namespace platform {
enum class DataLayout { kNCHW };
namespace dynload { using ::cudnnSoftmaxForward; }
struct ScopedTensorDescriptor {
  cudnnTensorDescriptor_t t;
  ScopedTensorDescriptor(){ fw_dnn(cudnnCreateTensorDescriptor(&t)); }
  ~ScopedTensorDescriptor(){ cudnnDestroyTensorDescriptor(t); }
  template<class T> cudnnTensorDescriptor_t descriptor(DataLayout, const std::vector<int>& d) {
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,half>);
    fw_require(d.size()==4);
    fw_dnn(cudnnSetTensor4dDescriptor(t,CUDNN_TENSOR_NCHW,(std::is_same_v<T,half> ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT),d[0],d[1],d[2],d[3]));
    return t;
  }
};
template<class T> struct CudnnDataType {
  static const float* kOne(){static const float v=1; return &v;}
  static const float* kZero(){static const float v=0; return &v;}
};
struct CUDADeviceContext {
  const FW &q;
  cudaStream_t stream() const {return q.stream;}
  cudnnHandle_t cudnn_handle() const {return static_cast<cudnnHandle_t>(q.handle);}
  cudaDeviceProp props() const {cudaDeviceProp p;int d;fw_check(cudaGetDevice(&d));fw_check(cudaGetDeviceProperties(&p,d));return p;}
  int GetSMCount() const {return props().multiProcessorCount;}
  int GetMaxThreadsPerBlock() const {return props().maxThreadsPerBlock;}
  int GetMaxPhysicalThreadCount() const {auto p=props();return p.maxThreadsPerMultiProcessor*p.multiProcessorCount;}
  int GetComputeCapability() const {auto p=props();return p.major*10+p.minor;}
};
}
namespace framework {
struct ExecutionContext {
  platform::CUDADeviceContext dev;
  Tensor *input, *output;
  template<class T> const T* Input(const char*) const {return input;}
  template<class T> T* Output(const char*) const {return output;}
  template<class T> T Attr(const char*) const {return 1;}
  int GetPlace() const {return 0;}
  const platform::CUDADeviceContext& cuda_device_context() const {return dev;}
  template<class D> const D& device_context() const {return dev;}
};
template<class T> struct OpKernel {
 virtual void Compute(const ExecutionContext&) const=0;
};
}
}
namespace phi {
using GPUContext=paddle::platform::CUDADeviceContext;
}
"""
SOFT_DIMS="""
paddle::framework::DDim dims{rows,cols};
if (q.inner!=1) dims.push_back(q.inner);
paddle::framework::Tensor in{x,dims}, out{y,dims};
paddle::framework::ExecutionContext ctx{{q},&in,&out};
"""
OUT_AXIS="""
namespace paddle { namespace operators {
inline int SizeOutAxis(int axis,const DDim& d){return std::accumulate(d.begin()+axis+1,d.end(),1,std::multiplies<int>());}
}}
"""


def generate(pr,side,source):
    return globals()["bind_"+ATTEMPT[pr]](pr,side,source)


def early_soft(pr,side,source):
    raw=source(O+("softmax_cudnn_op.cu.cc" if pr==29404 and side=="old" else "softmax_cudnn_op.cu"))
    defs=BASE+DNN
    if "VecSoftmaxForward" in raw:
        math=source(O+"math/math_cuda_utils.h")
        defs += "\n#define HALF_WARP 16\n#define WARP_SIZE 32\nnamespace paddle { namespace operators { namespace math {\n"
        for op in ("Sum","Max"):
            defs += between(math,"template <typename T>\n__inline__ __device__ T warpReduce"+op+"(", "\n}")+"\n}\n"
        defs += "}}}\n"
    if pr==31821 and side=="new":
        defs += imports(source(O+"softmax_impl.cuh"))+"\n"+OUT_AXIS
    src = between(raw, "namespace operators {","class SoftmaxGradCUDNNKernel")
    src = src[:src.rindex("template <typename T")]
    if "__global__ void MultiplyCUDAKernel" in src:
        src=edit(src,between(src,"template <typename T>\n__global__ void MultiplyCUDAKernel","\n}")+"\n}","")
    defs += "\nnamespace paddle {\n"+src+"\n}}\n"
    return Unit(defs,SOFT_DIMS+"SoftmaxCUDNNKernel<T>().Compute(ctx);",namespace="paddle::operators",dnn=True)


def bind_softmax(pr,side,source):
    if pr in (29404,30217,31821):
        return early_soft(pr,side,source)
    return later_soft(pr,side,source,False)



# The Eigen fallback needs a graph-safe stream and a temporary storage allocator.
# The q.workspace slab is freshly zeroed before first use and lives through replay.
EIGEN="""
#define EIGEN_USE_GPU
#include <unsupported/Eigen/CXX11/Tensor>
struct EStream : public Eigen::StreamInterface {
 const FW& q; cudaDeviceProp p; mutable size_t free_at=2048;
 EStream(const FW& args):q(args){
   int d;fw_check(cudaGetDevice(&d));fw_check(cudaGetDeviceProperties(&p,d));
 }
 const cudaStream_t& stream() const override {return q.stream;}
 const cudaDeviceProp& deviceProperties() const override {return p;}
 void* allocate(size_t b) const override {
   char* ptr=static_cast<char*>(q.workspace)+free_at;
   free_at+=(b+511)/512*512;
   fw_require(free_at<=q.workspace_bytes);return ptr;
 }
 void deallocate(void*) const override {}
 void* scratchpad() const override {return q.workspace;}
 unsigned int* semaphore() const override {return static_cast<unsigned int*>(q.workspace)+256;}
};
struct EDevice {
 Eigen::GpuDevice d;
 EDevice(EStream* p):d(p){}
 const Eigen::GpuDevice* eigen_device() const {return &d;}
};
namespace paddle { namespace operators {
template<class T> struct EigenMatrix {
 static auto From(framework::Tensor& t,DDim d){
  return Eigen::TensorMap<Eigen::Tensor<T,2,Eigen::RowMajor>>(t.data<T>(),d[0],d[1]);
 }
 static auto From(const framework::Tensor& t,DDim d){
  return Eigen::TensorMap<Eigen::Tensor<const T,2,Eigen::RowMajor>>(t.data<T>(),d[0],d[1]);
 }
};
"""
EIGEN_CALL="""
paddle::framework::DDim dims{rows,cols};
if (q.inner!=1) dims.push_back(q.inner);
paddle::framework::Tensor in{x,dims},out{y,dims};
EStream es(q);
LogSoftmaxFunctor<EDevice,T>()(EDevice(&es),&in,&out,1);
"""


def bind_logsoftmax(pr,side,source):
    if pr==40612 or (pr==38992 and side=="new"):
        return later_soft(pr,side,source,True)
    defs = BASE
    links=()
    raw=source(O+"log_softmax_op.cu")
    wide = (pr==32396 and side=="new") or pr==38992
    if wide:
        src = source(O+"math/functors.h" if pr==32396 else P+"funcs/functors.h")
        other = src if pr==32396 else source(P+"funcs/elementwise_functor.h")
        defs += "\nnamespace "+("paddle::operators::math" if pr==32396 else "phi::funcs")+" {\n"
        for text, name in ((src,"Max"), (other,"Add")):
            defs += between(text,"template <typename T>\nstruct "+name+"Functor {","\n};")+"\n};\n"
        defs+="}\n"
        call="""
        int d,m;fw_check(cudaGetDevice(&d));
        fw_check(cudaDeviceGetAttribute(&m,cudaDevAttrMultiProcessorCount,d));
        LaunchLogSoftmaxForwardCUDAKernelNotLastAxis<T,float>(y,x,rows,cols,q.inner,m,stream);
        """
    else:
        header = source(O+"log_softmax_op.h")
        assert "f612df273689a19d25b45ca4f8269463207c4fee" in source("cmake/external/eigen.cmake")
        assert "Eigen::RowMajor" in source("paddle/fluid/framework/eigen.h")
        defs += EIGEN+between(header,"static inline size_t SizeFromAxis(", "template <typename DeviceContext, typename T>\nclass LogSoftmaxKernel")+"\n}}\n"
        call = EIGEN_CALL
        links = ("-I"+str(DATA/"eigen"),)
    if pr!=31630 or side!="old":
        defs += between(raw,"namespace paddle {", "template <typename T>\nclass LogSoftmaxKernel<platform::CUDADeviceContext, T>")+"\n}}\n"
        call = """
if(q.inner==1 && cols<=1024 && cols*sizeof(T)<=4096){
    LaunchSoftmaxForwardForLastAxis<T,float>(y,x,cols,rows,stream);
} else {
"""+call+"\n}\n"
    return Unit(defs,call,("float","half") if pr==38992 else ("float",),namespace="paddle::operators",links=links)



PROPS="""
namespace paddle::platform {
inline int GetCurrentDeviceId(){int d;fw_check(cudaGetDevice(&d));return d;}
inline int GetGPUMultiProcessors(int d){int n;fw_check(cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,d));return n;}
inline int GetGPUMaxThreadsPerMultiProcessor(int d){int n;fw_check(cudaDeviceGetAttribute(&n,cudaDevAttrMaxThreadsPerMultiProcessor,d));return n;}
}
namespace phi::backends::gpu {
using namespace paddle::platform;
}
namespace phi::dtype {using paddle::operators::details::MPTypeTrait;}
#define PADDLE_THROW(...) throw -910
#define FULL_WARP_MASK 0xffffffff
#define CREATE_SHFL_MASK(mask,predicate) mask = __ballot_sync(FULL_WARP_MASK,(predicate))
"""
PRIM_AXIS="""
namespace phi::funcs {
template<typename T=int>
inline T SizeToAxis(int a,const DDim& d){return std::accumulate(d.begin(),d.begin()+a,T(1),std::multiplies<T>());}
template<typename T=int>
inline T SizeOutAxis(int a,const DDim& d){return std::accumulate(d.begin()+a+1,d.end(),T(1),std::multiplies<T>());}
}
namespace pten {
namespace dtype {using float16=half;}
namespace kps {}
using GPUContext=phi::GPUContext;
}
namespace paddle::operators {namespace kernel_primitives=pten::kps;}
namespace paddle::platform::dynload {using ::cudnnSoftmaxBackward;}
"""


def aligned(source):
    s = source(P+"funcs/aligned_vector.h")
    return "\nnamespace phi {\n"+between(s,"template <typename T, int Size>\nstruct alignas(sizeof(T) * Size) AlignedVector", "\n};")+"\n};\n}\n"


def primitive(source,pten):
    path = ("paddle/pten/kernels/" if pten else P)+"primitive/"
    ns = "pten" if pten else "phi"
    defs = imports(source(path+"kernel_primitives.h"))+"\n"
    for name in ("compute","datamover"):
        txt=imports(source(path+name+"_primitives.h"))
        txt=txt.replace(ns+("::framework" if pten else "")+"::DDim::kMaxRank","9")
        defs+=txt+"\n"
    defs+="\nnamespace "+ns+"::kps {\n"
    t=source(path+"functor_primitives.h")
    for name in ("Max","Add","Mul","Sub"):
        defs += between(t,"template <typename T>\nstruct "+name+"Functor {","\n};")+"\n};\n"
    return defs+"}\n"


def later_soft(pr,side,source,log):
    legacy = pr==38602
    defs = edit(BASE,"using paddle::operators::SizeToAxis;","")+DNN+PROPS+PRIM_AXIS
    defs += primitive(source,legacy)
    if legacy:
        defs+=OUT_AXIS
        ns = "paddle::operators"
        raw = source(O+"softmax_cudnn_op.cu.h")
    else:
        ns = "phi"
        raw = source(P+"gpudnn/softmax_gpudnn.h")
    if "phi::AlignedVector" in raw:
        defs += aligned(source)
    # The native CUDA half alias lacks Paddle's std::numeric_limits
    # specialization. Preserve the infinity bit-pattern used in padded lanes.
    limits=source(("paddle/pten/" if legacy else "paddle/phi/")+"common/float16.h")
    assert "raw_uint16_to_float16(0x7c00)" in limits
    for tp in ("T","Tx","Ty"):
        key=f"std::numeric_limits<{tp}>::infinity()"
        assert key in raw
        raw=raw.replace(key,f"static_cast<{tp}>(std::numeric_limits<float>::infinity())")
    if pr==46535 and side=="new":
        assert "#define MATRIX_SOFTMAX_ALIGN_BYTES 16" in raw
        assert "src + bid * dim_size" in raw and "reinterpret_cast<VecT*>" in raw
    defs += imports(raw)+"\n"
    call = "SoftmaxForwardCUDAKernelDriver<T,"+("true" if log else "false")+">(ctx.dev,in,1,&out);"
    return Unit(defs, SOFT_DIMS+call, namespace=ns,dnn=True)



CHECKS = """
#define PADDLE_ENFORCE_GE(x,y,...) fw_require((x)>=(y))
#define PADDLE_ENFORCE_LE(x,y,...) fw_require((x)<=(y))
#define PADDLE_ENFORCE_GT(x,y,...) fw_require((x)>(y))
#define PADDLE_ENFORCE_LT(x,y,...) fw_require((x)<(y))
#define PADDLE_ENFORCE_EQ(x,y,...) fw_require((x)==(y))
#define PADDLE_ENFORCE_NE(x,y,...) fw_require((x)!=(y))
struct Unlogged { template<class T> Unlogged& operator<<(const T&){return *this;} };
#define VLOG(level) Unlogged()
"""


def modern():
    s=edit(BASE," DDim d;",""" DDim d;
 int width=4;
 int dtype() const {return width;}
 const void* data() const {return p;}
 """)
    t=edit(DNN,"  int GetSMCount()", """  std::array<int,3> GetCUDAMaxGridDimSize() const {
    auto p=props();return {p.maxGridSize[0],p.maxGridSize[1],p.maxGridSize[2]};
  }
  template<class T> T* Alloc(framework::Tensor* t) const {return t->data<T>();}
  int GetSMCount()""")
    return s+t+CHECKS+PROPS+"""
#include <climits>
namespace phi {
inline int SizeOf(int w){return w;}
template<int N> struct Dim {
 int64_t data[N];
 HOSTDEVICE int64_t& operator[](int d){return data[d];}
 HOSTDEVICE int64_t operator[](int d) const {return data[d];}
};
}
"""


def launch1d(source,limit=False):
    h=source("paddle/phi/backends/gpu/gpu_launch_config.h")
    s = between(h, "#define PREDEFINED_BLOCK_SIZE 512", "inline GpuLaunchConfig GetGpuLaunchConfig2D(")
    s = s.replace("#define PREDEFINED_BLOCK_SIZE 512\n#endif", "#define PREDEFINED_BLOCK_SIZE 512")
    if limit:
        s += between(h,"template <typename Context>\nvoid LimitGridDim(","\n}")+"\n}\n"
    return s+"\n}}}\n"


def cuda_loop(source):
    return between(source("paddle/phi/backends/gpu/cuda/cuda_helper.h"),"#define CUDA_KERNEL_LOOP_TYPE(", "\n\n")+"\n"


def gather_parts(source,new,nd):
    defs = modern()+launch1d(source,limit=(nd and not new))
    h=source("paddle/phi/core/enforce.h")
    # Use the device variant on valid indices. It retains the error branch and trap.
    defs += between(h[h.index("#if defined(__CUDA_ARCH__)"):].split("#elif defined(__HIPCC__)")[0],
                    "#define PADDLE_ENFORCE(_IS_NOT_ERROR", "")+"\n"
    if new:
        defs += imports(source(P+"funcs/aligned_vector.h"))+"\nnamespace phi::kps::details {\n"
        defs += between(source(P+"primitive/datamover_primitives.h"),
                        "template <typename T, int VecSize>\nstruct alignas(sizeof(T) * VecSize) VectorType", "\n};")+"\n};\n}\n"
    return defs


def bind_gather(pr,side,source):
    legacy=pr==28458
    h=source((O if legacy else P+"funcs/")+"gather.cu.h")
    new=side=="new"
    if legacy:
        defs = modern()+"\nnamespace paddle::platform {\n"
        if new:
            defs+=between(source(F+"gpu_launch_config.h"),"inline int DivUp(", "inline GpuLaunchConfig GetGpuLaunchConfig2D")
        defs+="\n}\n"
        name = "paddle::operators"
    else:
        assert "if (axis_v != 0)" in source(P+"gpu/gather_kernel.cu")
        defs=gather_parts(source,new,not new)
        name="phi::funcs"
        if new:
            assert "&src, &index, /* axis= */ 0, output, ctx" in h
        else:
            defs+=cuda_loop(source)+"\nnamespace phi::funcs {\n"
            for key in ("__global__ void GatherCUDAKernel(", "void GPUGather("):
                defs+=between(h,"template <typename T, typename IndexT = int>\n"+key,"\n}")+"\n}\n"
            defs+="\n}\n"
    defs+="\nnamespace "+name+" {\n"
    start="template <typename T, typename U"+(", int VecSize" if new and not legacy else "")+">\n__global__ void GatherGPUKernel("
    defs+=between(h,start, "template <typename T, typename U>\n__global__ void GatherGradGPUKernel")+"\n}\n"
    call = """
using U=int32_t;
auto* input_data=static_cast<const T*>(q.x);
auto* out_data=y;
auto* index_data=static_cast<const U*>(q.ids);
"""
    if legacy:
        call+="""
framework::ExecutionContext ctx{{q},nullptr,nullptr};
int out_size=rows*q.k*q.inner, outer_dim_size=q.inner, inner_dim_size=rows;
int index_size=q.k, index_dim_size=cols;
"""
        begin = "  platform::GpuLaunchConfig config =" if new else "  int threads = 512;"
    else:
        call+="""
phi::GPUContext ctx{q};
phi::DenseTensor in{x,{rows,cols,q.inner},sizeof(T)}, dst{y,{rows,q.k,q.inner},sizeof(T)};
const auto* input=&in;
auto* out=&dst;
int64_t out_size=rows*q.k*q.inner, outer_dim_size=q.inner, inner_dim_size=rows;
int64_t index_size=q.k, index_dim_size=cols;
"""
        begin = "  int vec_size = 4;" if new else "  auto config = phi::backends::gpu::GetGpuLaunchConfig1D(ctx, out_size);"
    if pr==72225 and not new:
        call+="""
if(q.mode==1) {
    fw_require(rows==1);
    phi::DenseTensor src{x,{cols,q.inner},sizeof(T)},idx{q.ids,{q.k},sizeof(U)};
    GPUGather<T,U>(ctx,src,idx,&dst);
    return;
}
"""
    body=h.split("void GatherV2CUDAFunction(")[1].split("\n}")[0]
    call+=between(body,begin,"").replace("  auto stream =", "  auto unused_stream =")
    return Unit(defs,call,namespace=name,dnn=True)


def bind_gather_nd(pr,side,source):
    h=source(P+"funcs/gather.cu.h")
    new = side=="new"
    defs = gather_parts(source,new,True)
    if not new:
        defs+=cuda_loop(source)
    defs+=between(h,"namespace phi {", "template <typename T, typename IndexT = int>\nvoid GPUGatherNd(").replace("DDim::kMaxRank","9")+"\n}}\n"
    call="""
using IndexT=int;
phi::GPUContext ctx{q};
auto* p_input=static_cast<const T*>(q.x);
auto* p_output=y;
auto* p_index=static_cast<const IndexT*>(q.ids);
Dim<9> g_input_dims{};
g_input_dims[0]=rows;
g_input_dims[1]=cols;
g_input_dims[2]=q.inner;
const int64_t remain_numel=q.k, slice_size=q.inner, end_size=2;
"""
    call+=between(h.split("void GPUGatherNd(")[1].split("\n}")[0],"  int vec_size = 4;" if new else "  int block = 512;","")
    return Unit(defs,call,namespace="phi::funcs",dnn=True)



def bind_group(pr,side,source):
    raw=source(O+"group_norm_op.cu")
    h=source(P+"funcs/math_function_impl.h")
    assert 't.device(*context.eigen_device()) = t.constant(static_cast<T>(num));' in h
    assert "f612df273689a19d25b45ca4f8269463207c4fee" in source("cmake/external/eigen.cmake")
    defs=modern()+EIGEN.split("namespace paddle { namespace operators {")[0]
    if side=="new":
        defs+=primitive(source,False)
    defs+="""
namespace paddle::framework {enum class DataLayout { kNCHW,kNHWC };}
namespace paddle::platform {
__device__ __forceinline__ float CudaAtomicAdd(float* ptr,float v){return atomicAdd(ptr,v);}
}
namespace paddle::operators {namespace kps=phi::kps;}
"""
    defs+=between(raw,"namespace paddle {","template <typename T>\nclass GroupNormKernel<")+"\n}}\n"
    call="""
platform::CUDADeviceContext dev_ctx{q};
fw_require(cols%q.groups==0);
const auto data_layout=q.mode==0?DataLayout::kNCHW:DataLayout::kNHWC;
const int C=cols, W=q.k, imsize=q.inner, groups=q.groups, group_size=C/groups;
int x_dims[]={rows};
T epsilon=1.e-5f;
const T* x_data=x;
T* y_data=y;
T* mean_data=static_cast<T*>(q.a);
T* var_data=static_cast<T*>(q.b);
T* temp_var_data=static_cast<T*>(q.workspace)+1024;
const T* scale_data=static_cast<const T*>(q.scale);
const T* bias_data=static_cast<const T*>(q.bias);
EStream es(q);
EDevice context(&es);
for(T* p: {mean_data,temp_var_data}){
 Eigen::TensorMap<Eigen::Tensor<T,1,Eigen::RowMajor>> t(p,rows*groups);
 t.device(*context.eigen_device()) = t.constant(static_cast<T>(0));
}
"""
    body=raw.split("    int imsize = 1;")[1].split("\n  }\n};")[0]
    call+=body[body.index("#ifdef __HIPCC__"):]
    return Unit(defs,call,("float",),namespace="paddle::operators",dnn=True,links=("-I"+str(DATA/"eigen"),))


def bind_prelu(pr,side,source):
    funcs=imports(source(P+"gpu/prelu_funcs.h"))
    raw=source(P+"gpu/prelu_kernel.cu")
    defs=modern()
    if side=="old":
        defs+=cuda_loop(source)+"\n#define CUDA_KERNEL_LOOP(i,n) CUDA_KERNEL_LOOP_TYPE(i,n,int)\n"
    else:
        defs+=launch1d(source)+primitive(source,False)
        defs+=imports(source(P+"funcs/aligned_vector.h"))+"\n"+imports(source(P+"funcs/index_impl.cu.h"))+"\n"
        for path in ("core/utils/unroll_array_ops.h","core/utils/array.h","kernels/funcs/function_traits.h"):
            defs+=imports(source("paddle/phi/"+path))+"\n"
        element=source(P+"funcs/elementwise_base.h")
        defs+=between(element,"namespace phi {","template <typename T, typename DeviceContext>\nclass RowwiseTransformIterator;")
        defs+=between(element,"#if defined(__NVCC__) || defined(__HIPCC__) || defined(__xpu__)\n\n// static unroller","")
    defs+=funcs
    call="""
fw_require(q.mode>=0 && q.mode<=3);
const std::string mode = q.mode==0?"all":(q.mode==3?"element":"channel");
const std::string data_format=q.mode==2?"NHWC":"NCHW";
const int numel=rows*cols*q.inner;
const DDim dim=q.mode==2?DDim{rows,q.inner,cols}:DDim{rows,cols,q.inner};
const auto x_rank=dim.size();
GPUContext dev_ctx{q};
DenseTensor dst{y,dim,sizeof(T)};
DenseTensor *out=&dst;
const T *x_ptr=x, *alpha_ptr=static_cast<const T*>(q.scale);
T* o_ptr=y;
"""
    call+='DenseTensor input{x,dim,sizeof(T)};\n'
    call+=between(raw,'  if (mode == "channel") {', "\n}\n").replace("{&x}","{&input}")
    return Unit(defs,call,namespace="phi",dnn=True)



TOP_BASE="""
#define FINAL_MASK 0xffffffff
#define WARP_SIZE 32
#define MAX_NUM_THREADS 1024
#define LOG(level) Unlogged()
namespace paddle::platform {
template<class T> __device__ __forceinline__ T CudaShuffleSync(unsigned mask, T x,int lane,int width=32){
    return __shfl_sync(mask,x,lane,width);
}
template<class T> __device__ __forceinline__ void CudaAtomicAdd(T* p,T delta){atomicAdd(p,delta);}
}
"""


def bind_topk(pr,side,source):
    if pr in (21087,30403):
        return early_topk(pr,side,source)
    if pr==78409 and side=="new":
        return modern_topk(source)
    return matrix_topk(pr,side,source)


def early_topk(pr,side,source):
    # Provide a fixed temporary allocator for CUB and Eigen. The historical
    # dimensions passed to the index slice are left intact, even for k < width.
    e="""
namespace paddle::framework {
template<class T> DDim make_ddim(const std::vector<T>& v){return DDim(v.begin(),v.end());}
}
namespace paddle::operators {
template<class T> struct EigenMatrix {
 static auto From(framework::Tensor& t,DDim d) {
   return Eigen::TensorMap<Eigen::Tensor<T,2,Eigen::RowMajor>>(t.data<T>(),d[0],d[1]);
 }
 static auto From(framework::Tensor& t){return From(t,t.d);}
};
template<class Context,class T>
void TransCompute(int rank,const Context& ctx,const framework::Tensor& in,
                  framework::Tensor* out,const std::vector<int>& perm){
 fw_require(rank==2 && perm[0]==1 && perm[1]==0);
 Eigen::array<int,2> p{1,0};
 Eigen::TensorMap<Eigen::Tensor<const T,2,Eigen::RowMajor,int>> src(in.data<T>(),in.d[0],in.d[1]);
 Eigen::TensorMap<Eigen::Tensor<T,2,Eigen::RowMajor,int>> dst(out->data<T>(),out->d[0],out->d[1]);
 dst.device(*ctx.eigen_device())=src.shuffle(p);
}
}
"""
    defs=modern()+TOP_BASE
    defs=EIGEN.split("namespace paddle { namespace operators {")[0]+"\nstatic thread_local EStream *pool;\n"+defs
    defs=edit(defs," void *p;"," void *p=nullptr;")
    defs=edit(defs," template<class T> T* mutable_data(int) {return data<T>();}", """
 void Resize(DDim dims) {d=dims;}
 template<class T> T* mutable_data(int,size_t bytes=0) {
    if (!p) p=pool->allocate(bytes ? bytes : numel()*sizeof(T));
    return data<T>();
 }
 template<class T> T* mutable_data(const DDim& dim,int){d=dim;return mutable_data<T>(0);}
""")
    defs=edit(defs,"  int GetSMCount()", """
  int GetPlace() const {return 0;}
  const Eigen::GpuDevice* dev=nullptr;
  const Eigen::GpuDevice* eigen_device() const {return dev;}
  int GetSMCount()""")
    defs+=e
    call="""
fw_require(q.k>0 && q.k<=cols);
EStream es(q);pool=&es;
EDevice ed(&es);
platform::CUDADeviceContext dev_ctx{q,&ed.d};
const int64_t input_height=rows, input_width=cols;
int k=q.k;
const bool largest=true;
const T* input_data=x;T* output_data=y;
int64_t* indices_data=static_cast<int64_t*>(q.a);
"""
    if pr==21087:
        raw=source(O+"top_k_op.cu")
        ops=between(raw,"namespace paddle {", "template <typename T>\nclass TopkOpCUDAKernel")
        defs+=ops.replace(".GetCUDAMaxGridDimSize().x",".GetCUDAMaxGridDimSize()[0]")+"\n}}\n"
        if side=="new":
            call+="""
Tensor a{x,{rows,cols}},b{y,{rows,k}},c{indices_data,{rows,k}};
Tensor* input=&a,*output=&b,*indices=&c;
"""
            part=between(raw,"    if ((input_width <= 1024","    int64_t* indices_data =")
            call+=part.replace("LOG(INFO)","throw -930;LOG(INFO)")
        call+=between(raw,"    const int kMaxHeight = 2048;", "\n  }\n};").replace("    auto& dev_ctx = ctx.cuda_device_context();","")
    else:
        raw=source(O+"top_k_v2_op.cu")
        op=source(O+"top_k_function_cuda.h")
        assert "math::Transpose<DeviceContext, T, 2>" in source(O+"transpose_op.h")
        assert "To32BitIndex(eigen_in).shuffle(permute)" in source(O+"math/math_function_impl.h")
        defs+=between(op,"namespace paddle {","}  // namespace paddle").replace(".GetCUDAMaxGridDimSize().x",".GetCUDAMaxGridDimSize()[0]")+"\n}\n"
        defs+=between(raw,"#define FIXED_BLOCK_DIM_BASE","template <typename DeviceContext, typename T>\nclass TopkV2OpCUDAKernel")
        call+="""
Tensor a{x,{cols,rows}},b{y,{k,rows}},c{indices_data,{k,rows}};
Tensor *input=&a,*output=&b,*indices=&c;
const int ndims=2;
std::vector<int> trans{1,0};
Tensor trans_input,trans_ind,trans_out;
trans_input.mutable_data<T>({rows,cols},0);
TransCompute<platform::CUDADeviceContext,T>(ndims,dev_ctx,*input,&trans_input,trans);
trans_ind.mutable_data<int64_t>({rows,k},0);
trans_out.mutable_data<T>({rows,k},0);
"""
        body=between(raw,"      const int64_t input_width = trans_dims[trans_dims.size() - 1];","\n    }\n  }\n};")
        call+=body[body.index("      if (("):].replace("LOG(INFO)","throw -930;LOG(INFO)")
    return Unit(defs,call,("float",),namespace="paddle::operators",links=("-I"+str(DATA/"eigen"),),dnn=True)



def matrix_topk(pr,side,source):
    is_phi=pr==78409
    namespace="phi" if is_phi else "paddle::operators"
    h=source((P+"funcs/" if is_phi else O)+"top_k_function_cuda.h")
    raw=source(P+"gpu/top_k_kernel.cu")
    defs=modern()+TOP_BASE
    if is_phi:
        defs += launch1d(source)
        defs += """
namespace phi::backends::gpu {
using paddle::platform::CudaShuffleSync;
using paddle::platform::CudaShuffleDownSync;
}
"""
    elif pr==45312 and side=="new":
        gpu=source(F+"device/gpu/gpu_launch_config.h")
        defs+=between(gpu,"#define PREDEFINED_BLOCK_SIZE 512","inline GpuLaunchConfig GetGpuLaunchConfig2D").replace(
            "#define PREDEFINED_BLOCK_SIZE 512\n#endif","#define PREDEFINED_BLOCK_SIZE 512")+"\n}}\n"
    defs+=between(raw,"#define FIXED_BLOCK_DIM_BASE(", "template <typename T, typename Context>")+"\n"
    defs+="namespace "+("phi::funcs" if is_phi else "paddle::operators")+" {\n"
    if pr==40941 and side=="new":
        f=source(P+"primitive/functor_primitives.h")
        defs+="namespace kernel_primitives {\n"+between(f,"template <typename T>\nstruct AddFunctor {","\n};")+"\n};\n}\n"
    end = "/*---------------------------Radix TopK Begin" if pr!=40941 else "template <typename T, int MaxLength, int BlockSize>\n__global__ void AssignGrad"
    part=between(h,"inline static int GetDesiredBlockDim(",end)
    if pr==40941 and side=="new":
        part=edit(part,"v.to_half()","v")
    defs+=part+"\n}\n"
    if not is_phi:
        defs+="namespace ops = paddle::operators;\n"
    call="""
const int64_t input_height=rows, input_width=cols;
const int k=q.k;
const bool largest=true;
const T* input_data=x;T* output_data=y;
int64_t* indices_data=static_cast<int64_t*>(q.a);
phi::GPUContext dev_ctx{q};
"""
    if is_phi:
        call+="fw_require(k>1 && (cols<128 || k<cols*0.25));\n"
    else:
        call+="fw_require(k>=1 && (cols<128 || k<cols*0.75));\n"
    if pr==40941 and side=="new":
        call+=between(raw,"    if (input_width >= 1024 && input_height == 1) {","      // 2. Sort if needed")
        defs,sort=sorted_radix(defs,source,h)
        call+=sort
    part=raw[raw.index("    const int kMaxHeight = 2048;"):]
    call += part[:part.index("\n  } else {")]
    return Unit(defs,call,("float",),namespace=namespace,dnn=True)



def modern_topk(source):
    defs=edit(modern(), " int width=4;", """
 DDim strides() const {
   DDim v(d.size(),1);
   for(int i=int(d.size())-2;i>=0;--i) v[i]=d[i+1]*v[i+1];
   return v;
 }
 int width=4;""")
    defs+="""
namespace phi {
using ::gpuStream_t;
struct Place {};
using StreamId=uintptr_t;
using Stream=uintptr_t;
namespace memory_utils {
struct Allocation {
  void* p;
  Allocation* operator->(){return this;}
  void* ptr(){return p;}
};
thread_local void* mem;
thread_local size_t cap,used;
inline Allocation Alloc(Place,size_t n,Stream){
  size_t offset=used;
  used+=(n+511)/512*512;
  fw_require(used<=cap);
  return {static_cast<char*>(mem)+offset};
}
}
namespace backends::gpu {
cudaDeviceProp GetDeviceProperties(int device){
  cudaDeviceProp v;fw_check(cudaGetDeviceProperties(&v,device));return v;
}
}
}
"""
    h=imports(source(P+"funcs/top_k_cuda_kernel.h"))
    # The study compares float inputs. Do not instantiate specializations
    # referencing the framework's separate half classes.
    h=edit(h,between(h,"template <>\nstruct TopKTypeConfig<phi::dtype::float16>", "template <>\nstruct TopKTypeConfig<uint8_t>"),"")
    defs+=h
    raw=source(P+"gpu/top_k_kernel.cu")
    call="""
fw_require(q.k>1 && q.k<=4096 && (cols<128 || q.k<cols*0.25));
const int k=q.k,axis=1,dim=1;
int64_t sliceSize=cols;
const bool largest=true;
using Context=GPUContext;
Context dev_ctx{q};
DenseTensor input_contiguous{x,{rows,cols}}, dst{y,{rows,k}}, idx{q.a,{rows,k}};
auto *out=&dst,*indices=&idx;
const auto in_dims=input_contiguous.dims();
int device_id; fw_check(cudaGetDevice(&device_id));
Place place{};
memory_utils::mem=q.workspace;
memory_utils::cap=q.workspace_bytes;
memory_utils::used=0;
"""
    call+=between(raw,"#define TOPK_RUN_K(INDEX_T, DIM, LAUNCH_FUNCTION_NAME)", "  // Sort the results if needed")
    call+=between(raw,"      topk_impl::sortKeyValueInplace<T, Context>(", "    } else {")
    return Unit(defs,call,("float",),namespace="phi",dnn=True)



def bind_layer(pr,side,source):
    from .framework_pd_norm import layer
    return layer(pr,side,source)


def bind_fused_layer(pr,side,source):
    from .framework_pd_norm import fused
    return fused(pr,side,source)


def bind_rms(pr,side,source):
    from .framework_pd_norm import rms
    return rms(pr,side,source)


def sorted_radix(defs,source,h):
    # Only #40941, when sorted and height is one. This second CUB pass is a
    # full sort of the k selected results. No Eigen slicing is reached.
    impl=between(h,"template <typename T>\nbool SortTopk(", "  auto& dev = *ctx.eigen_device();")
    impl+="  fw_require(k==num_cols);\n  return true;\n}\n"
    segment=between(h,"struct SegmentOffsetIter {","\n};")+"\n};\n"
    segment=segment.replace("EIGEN_DEVICE_FUNC", "HOSTDEVICE").replace("EIGEN_STRONG_INLINE","inline")
    impl=segment+impl
    gather=source(P+"funcs/gather.cu.h")
    defs=edit(defs," void *p;"," void *p=nullptr;")
    defs=edit(defs," template<class T> T* mutable_data(int) {return data<T>();}", """
 void Resize(DDim dims) {d=dims;}
 template<class T> T* mutable_data(int,size_t bytes=0) {
    if(!p) p=workspace->alloc(bytes ? bytes : sizeof(T)*numel());
    return data<T>();
 }
""")
    defs=edit(defs,"  int GetSMCount()", "  int GetPlace() const {return 0;}\n  int GetSMCount()")
    defs="""
struct Slab {
 const FW& q;
 size_t offset=0;
 void* alloc(size_t n) {
    auto ptr=static_cast<char*>(q.workspace)+offset;
    offset+=(n+511)/512*512;
    fw_require(offset<=q.workspace_bytes);
    return ptr;
 }
};
static thread_local Slab *workspace;
"""+defs+"""
namespace phi {
template<class I> DDim make_ddim(const std::vector<I>& d){return {d.begin(),d.end()};}
}
namespace paddle::operators {
using Tensor=framework::Tensor;
"""+impl+"\n}\n"
    defs+=cuda_loop(source)+"\nnamespace phi::funcs {\n"
    for name in ("__global__ void GatherCUDAKernel(", "void GPUGather("):
        defs+=between(gather, "template <typename T, typename IndexT = int>\n"+name,"\n}")+"\n}\n"
    call="""
if(q.mode==0) return;
using phi::DenseTensor;
namespace pf=phi::funcs;
Slab scratch{q};
workspace=&scratch;
DenseTensor out{output_data,{k}},indices{indices_data,{k}};
DenseTensor sorted_output{scratch.alloc(sizeof(T)*k),{k}};
DenseTensor sorted_indices{scratch.alloc(sizeof(int64_t)*k),{k}};
DenseTensor gather_indices{scratch.alloc(sizeof(int64_t)*k),{k}};
fw_require(ops::SortTopk<T>(dev_ctx,&out,k,input_height,k,&sorted_output,&sorted_indices,largest));
pf::GPUGather<int64_t,int64_t>(dev_ctx,indices,sorted_indices,&gather_indices);
fw_check(cudaMemcpyAsync(indices_data,gather_indices.p,k*sizeof(int64_t),cudaMemcpyDeviceToDevice,stream));
fw_check(cudaMemcpyAsync(output_data,sorted_output.p,k*sizeof(T),cudaMemcpyDeviceToDevice,stream));
return;
}
"""
    return defs+"\n}\n",call
