#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/instruction/wgmma.h>
#include <tl_templates/cuda/gemm.h>
#include <tl_templates/cuda/copy.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void func_kernel(half_t* __restrict__ Ct, const half_t* __restrict__ Wt, const half_t* __restrict__ Xp);
extern "C" __global__ void __launch_bounds__(256, 1) func_kernel(half_t* __restrict__ Ct, const half_t* __restrict__ Wt, const half_t* __restrict__ Xp) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* As = ((void*)((char*)buf_dyn_shmem + 0));
  void* Bs = ((void*)((char*)buf_dyn_shmem + 65536));
  float Cl[128];
  half_t Ct_local_cast[2];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(Cl + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int t = 0; t < 9; ++t) {
    for (int kc = 0; kc < 2; ++kc) {
      __syncthreads();
      #pragma unroll
      for (int i_1 = 0; i_1 < 16; ++i_1) {
        *(uint4*)(((half_t*)As) + ((((((((((int)threadIdx.x) & 15) >> 3) * 16384) + (i_1 * 1024)) + ((((int)threadIdx.x) >> 4) * 64)) + (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)(Wt + (((((t * 65536) + (i_1 * 4096)) + ((((int)threadIdx.x) >> 4) * 256)) + (kc * 128)) + ((((int)threadIdx.x) & 15) * 8)));
      }
      #pragma unroll
      for (int i_2 = 0; i_2 < 64; ++i_2) {
        ((half_t*)Bs)[(((((((((((int)threadIdx.x) & 127) >> 6) * 8192) + (i_2 * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + (((((((int)threadIdx.x) & 63) >> 5) + ((i_2 & 3) >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + (i_2 & 1)) & 1) * 16)) + ((((((int)threadIdx.x) >> 7) + ((((int)threadIdx.x) & 15) >> 3)) & 1) * 8)) + (((int)threadIdx.x) & 7))] = Xp[(((((((((((int)blockIdx.x) >> 7) * 4326400) + (kc * 2163200)) + (i_2 * 33800)) + ((((int)threadIdx.x) >> 7) * 16900)) + ((t / 3) * 130)) + ((((int)blockIdx.x) & 127) * 130)) + (((int)threadIdx.x) & 127)) + (t % 3))];
      }
      {
        tl::GmmaDescriptor desc_a;
        tl::GmmaDescriptor desc_b;
        __syncthreads();
        tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a, (&(((half_t*)As)[0])));
        tl::initialize_wgmma_descriptor<1, 1024, 64>(desc_b, (&(((half_t*)Bs)[0])));
        tl::warpgroup_fence_operand(reinterpret_cast<float*>(Cl + 0), 128);
        tl::warpgroup_arrive();
        tl::fence_proxy_async();
        #pragma unroll
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          #pragma unroll
          for (int ki = 0; ki < 8; ++ki) {
            tl::wgmma_ss<tl::DataType::kFloat16, tl::DataType::kFloat16, tl::DataType::kFloat32, 64, 64, 16, false, true, 1, 1>(uint64_t(desc_a + (((((ki >> 2) * 32768) + (i_3 * 8192)) + ((ki & 3) * 32)) >> 4)), uint64_t(desc_b + ((((((int)threadIdx.x) >> 7) * 16384) + (ki * 2048)) >> 4)), ((uint32_t*)(Cl + (i_3 * 32))), 1);
          }
        }
        tl::warpgroup_commit_batch();
        tl::warpgroup_wait<0>();
        tl::warpgroup_fence_operand(reinterpret_cast<float*>(Cl + 0), 128);
      }
    }
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 64; ++i_4) {
    uint1 __1;
    float2 v_ = *(float2*)(Cl + (i_4 * 2));
    ((half2*)(&__1))[0] = __float22half2_rn(((float2*)(&v_))[0]);
    *(uint1*)(Ct_local_cast + 0) = __1;
    *(uint1*)(Ct + ((((((((((((int)blockIdx.x) >> 7) * 4194304) + ((i_4 >> 4) * 1048576)) + (((((int)threadIdx.x) & 127) >> 5) * 262144)) + ((i_4 & 1) * 131072)) + (((((int)threadIdx.x) & 31) >> 2) * 16384)) + ((((int)blockIdx.x) & 127) * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + (((i_4 & 15) >> 1) * 8)) + ((((int)threadIdx.x) & 3) * 2))) = *(uint1*)(Ct_local_cast + 0);
  }
}

