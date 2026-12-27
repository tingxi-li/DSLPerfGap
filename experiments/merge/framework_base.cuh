// Shared C ABI. Numbers of rows and columns refer to logical operation axes.
// All storage is allocated by the driver before capturing any launch.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <type_traits>
#include <tuple>
#include <string>
#include <utility>
#include <cstdio>
struct FW {
  cudaStream_t stream;
  void *handle;
  void *x,*scale,*bias,*ids,*y,*a,*b,*workspace;
  int m,n,inner,groups,k,type,flags,mode;
  int64_t workspace_bytes;
};
inline void fw_check(cudaError_t err) {
  if (err!=cudaSuccess) throw static_cast<int>(err);
}
inline void fw_require(bool ok) {
  if (!ok) throw -900;
}
