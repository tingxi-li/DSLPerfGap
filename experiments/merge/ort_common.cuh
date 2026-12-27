// CPU-only binding and omitted framework types for fixed, valid inputs.
// Included in the generated translation unit before the exact device fragments.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>
#include <cstdint>
#include <numeric>
#include <limits>
#include <functional>
#include <memory>
#include <cstring>
#include <iostream>
#include <string>
#include <type_traits>
#include <stdexcept>

#define ORT_ENFORCE(expr, ...) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
#define ORT_THROW(...) throw std::runtime_error("invalid operator setup")
#define ORT_MAKE_STATUS(...) Status(false)
#define ORT_RETURN_IF_ERROR(expr) do { Status st = (expr); if (!st.IsOK()) return st; } while(0)
#define CUDA_CALL(expr) ORT_ENFORCE((expr) == cudaSuccess)
#define CUDA_KERNEL_ASSERT(expr) assert(expr)
namespace gsl {
template<class T> struct span {
    span(T* p,size_t len): address(p), n(len){}
    span(const std::vector<std::remove_const_t<T>>& v): address(v.data()),n(v.size()){}
    T* address;
    size_t n;
    T* data() const {return address;}
    size_t size() const {return n;}
    T& operator[](size_t i) const {return address[i];}
    T* begin() const {return address;}
    T* end() const {return address+n;}
};
template<typename To,typename From> To narrow(From x){return static_cast<To>(x);}
}
namespace onnxruntime {
namespace common {
struct Status {
    bool ok;
    explicit Status(bool value=true): ok(value){}
    static Status OK(){return Status();}
    bool IsOK() const {return ok;}
};
}
using common::Status;
namespace cuda {
template<class T> struct ToCudaType {using MappedType=T;};
struct DeviceProp {
  static cudaDeviceProp GetDeviceProps(){
    int d=0;
    cudaDeviceProp p;
    CUDA_CALL(cudaGetDevice(&d));
    CUDA_CALL(cudaGetDeviceProperties(&p,d));
    return p;
  }
};
static thread_local cudaStream_t active_stream = nullptr;
}
}
using I=int64_t;
using V=std::vector<I>;
using D=std::vector<int>;
static I count_dim(const V& v){
    return std::accumulate(v.begin(),v.end(),I{1},std::multiplies<I>());
}
static V strides(const V& v){
    V ret(v.size(),1);
    for(int i=int(v.size())-2; i>=0; --i) ret[i]=v[i+1]*ret[i+1];
    return ret;
}
struct TensorShape: public V {
    explicit TensorShape(const V& extents):V(extents){}
    size_t NumDimensions() const {return size();}
    const V& GetDims() const {return *this;}
    I SizeToDimension(int i) const {return count_dim(V(begin(),begin()+i));}
    I SizeFromDimension(int i) const {return count_dim(V(begin()+i,end()));}
    I Size() const {return count_dim(*this);}
};
using Action=std::function<void(cudaStream_t)>;
struct Request {
    const I* fields;
    void** buffers;
    V list(int index) const {
        const I* f=fields+index*64;
        ORT_ENFORCE(0<=index && index<16 && f[0]>=0 && f[0]<64);
        return V(f+1,f+1+f[0]);
    }
    I param(int index) const {return list(0).at(index);}
    template<class T> T* ptr(int i) const {return reinterpret_cast<T*>(buffers[i]);}
};
