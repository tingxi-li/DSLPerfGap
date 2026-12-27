// GPU scratch is owned by the Python caller. CPU copies and their device
// counterparts are constant during a replay, including generic ND branches.
#include <mutex>
#define CUDA_RETURN_IF_ERROR(expr) CUDA_CALL(expr)
namespace gsl {
template<class To,class From> To narrow_cast(From x){return static_cast<To>(x);}
}
namespace onnxruntime {
enum ResizeNearestMode {SIMPLE,ROUND_PREFER_FLOOR,ROUND_PREFER_CEIL,FLOOR,CEIL,NearestModeCount};
enum ResizeCoordinateTransformationMode {
    ASYMMETRIC,HALF_PIXEL,PYTORCH_HALF_PIXEL,TF_HALF_PIXEL_FOR_NN,ALIGN_CORNERS,TF_CROP_AND_RESIZE,
    CoordinateTransformationModeCount
};
enum UpsampleMode {NN,LINEAR,CUBIC};
namespace cuda {
struct CudaKernel {
    template<class T> struct CudaAsyncBuffer {
        std::vector<T> v;
        T* d;
        CudaAsyncBuffer(const std::vector<T>& values,void* scratch,int slot): v(values) {
            ORT_ENFORCE(slot>=0 && slot<8 && sizeof(T)*v.size()<=1024);
            d=reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(scratch)+slot*1024);
            CUDA_CALL(cudaMemcpy(d,v.data(),sizeof(T)*v.size(),cudaMemcpyHostToDevice));
        }
        size_t count() const {return v.size();}
        T* CpuPtr(){return v.data();}
        T* GpuPtr(){return d;}
        gsl::span<T> CpuSpan(){return {v.data(),v.size()};}
        Status CopyToGpu(){return Status::OK();}
    };
};
}
}
template<class T> using Meta=onnxruntime::cuda::CudaKernel::CudaAsyncBuffer<T>;
