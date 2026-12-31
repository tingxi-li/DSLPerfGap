#include <tl_templates/cuda/gemm.h>
#include <tl_templates/cuda/copy.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void func_kernel(half_t* __restrict__ Ct, __grid_constant__ const CUtensorMap Wt_desc, half_t* __restrict__ Xp);
extern "C" __global__ void __launch_bounds__(512, 1) func_kernel(half_t* __restrict__ Ct, __grid_constant__ const CUtensorMap Wt_desc, half_t* __restrict__ Xp) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  float Cl[128];
  __shared__ uint64_t mbarrier_mem[2];
  auto mbarrier = reinterpret_cast<Barrier*>(mbarrier_mem);
  if (tl::tl_shuffle_elect<0>()) {
    tl::prefetch_tma_descriptor(Wt_desc);
    mbarrier[0].init(256);
    mbarrier[1].init(256);
  }
  __syncthreads();
  if (256 <= ((int)threadIdx.x)) {
    tl::warpgroup_reg_dealloc<24>();
    for (int t = 0; t < 9; ++t) {
      for (int kc = 0; kc < 2; ++kc) {
        mbarrier[1].wait((kc ^ 1));
        if (tl::tl_shuffle_elect<256>()) {
          mbarrier[0].expect_transaction(65536);
          tl::tma_load(Wt_desc, mbarrier[0], (&(((half_t*)buf_dyn_shmem)[0])), (kc * 128), 0, t);
          tl::tma_load(Wt_desc, mbarrier[0], (&(((half_t*)buf_dyn_shmem)[16384])), ((kc * 128) + 64), 0, t);
        }
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          ((half_t*)buf_dyn_shmem)[((((((((((((int)threadIdx.x) & 127) >> 6) * 8192) + (i * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + (((((((int)threadIdx.x) & 63) >> 5) + ((i & 3) >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + (i & 1)) & 1) * 16)) + ((((((int)threadIdx.x) >> 7) + ((((int)threadIdx.x) & 15) >> 3)) & 1) * 8)) + (((int)threadIdx.x) & 7)) + 32640)] = Xp[((((((((((((int)blockIdx.x) >> 7) * 4326400) + (kc * 2163200)) + (i * 33800)) + ((((int)threadIdx.x) >> 7) * 16900)) + ((t / 3) * 130)) + ((((int)blockIdx.x) & 127) * 130)) + (((int)threadIdx.x) & 127)) + (t % 3)) - 33800)];
        }
        tl::fence_proxy_async();
        tl::mbarrier_cp_async_arrive(mbarrier[0]);
        mbarrier[0].arrive();
      }
    }
  } else {
    tl::warpgroup_reg_alloc<240>();
    #pragma unroll
    for (int i_1 = 0; i_1 < 64; ++i_1) {
      *(float2*)(Cl + (i_1 * 2)) = make_float2(0x0p+0f/*0.000000e+00*/, 0x0p+0f/*0.000000e+00*/);
    }
    tl::fence_proxy_async();
    for (int t_1 = 0; t_1 < 9; ++t_1) {
      for (int kc_1 = 0; kc_1 < 2; ++kc_1) {
        mbarrier[0].wait(kc_1);
        tl::gemm_ss<256, 128, 128, 4, 2, 0, 0, 0, 128, 128, 0, 0, true>((&(((half_t*)buf_dyn_shmem)[0])), (&(((half_t*)buf_dyn_shmem)[32768])), (&(Cl[0])));
        mbarrier[1].arrive();
      }
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 64; ++i_2) {
      uint1 __1;
      float2 v_ = *(float2*)(Cl + (i_2 * 2));
      ((half2*)(&(__1.x)))->x = (half_t)(v_.x);
      ((half2*)(&(__1.x)))->y = (half_t)(v_.y);
      *(uint1*)(Ct + ((((((((((((int)blockIdx.x) >> 7) * 4194304) + ((i_2 >> 4) * 1048576)) + (((((int)threadIdx.x) & 127) >> 5) * 262144)) + ((i_2 & 1) * 131072)) + (((((int)threadIdx.x) & 31) >> 2) * 16384)) + ((((int)blockIdx.x) & 127) * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + (((i_2 & 15) >> 1) * 8)) + ((((int)threadIdx.x) & 3) * 2))) = __1;
    }
  }
}


#define ERROR_BUF_SIZE 1024
static char error_buf[ERROR_BUF_SIZE];

extern "C" const char* get_last_error() {
    return error_buf;
}

extern "C" int init() {
    error_buf[0] = '\0';
    
    cudaError_t result_func_kernel = cudaFuncSetAttribute(func_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    if (result_func_kernel != CUDA_SUCCESS) {
        snprintf(error_buf, ERROR_BUF_SIZE, "Failed to set the allowed dynamic shared memory size to %d with error: %s", 98304, cudaGetErrorString(result_func_kernel));
        return -1;
    }

    return 0;
}

extern "C" int call(half_t* __restrict__ Xp, half_t* __restrict__ Wt, half_t* __restrict__ Ct, cudaStream_t stream=cudaStreamDefault) {

	CUtensorMap Wt_desc;
	CUtensorMapDataType Wt_desc_type= (CUtensorMapDataType)6;
	cuuint32_t Wt_desc_tensorRank= 3;
	void *Wt_desc_globalAddress= Wt;
	cuuint64_t Wt_desc_globalDim[3]= {256,256,9};
	cuuint64_t Wt_desc_globalStride[3]= {2,512,131072};
	cuuint32_t Wt_desc_boxDim[3]= {64,256,1};
	cuuint32_t Wt_desc_elementStrides[3]= {1,1,1};
	CUtensorMapInterleave Wt_desc_interleave= (CUtensorMapInterleave)0;
	CUtensorMapSwizzle Wt_desc_swizzle= (CUtensorMapSwizzle)3;
	CUtensorMapL2promotion Wt_desc_l2Promotion= (CUtensorMapL2promotion)2;
	CUtensorMapFloatOOBfill Wt_desc_oobFill= (CUtensorMapFloatOOBfill)0;

	CUresult Wt_desc_result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
    &Wt_desc, Wt_desc_type, Wt_desc_tensorRank, Wt_desc_globalAddress, Wt_desc_globalDim, Wt_desc_globalStride + 1, Wt_desc_boxDim, Wt_desc_elementStrides, Wt_desc_interleave, Wt_desc_swizzle, Wt_desc_l2Promotion, Wt_desc_oobFill);

	if (Wt_desc_result != CUDA_SUCCESS) {
		std::stringstream ss;
		ss << "Error: Failed to initialize the TMA descriptor Wt_desc";
		snprintf(error_buf, ERROR_BUF_SIZE, "%s", ss.str().c_str());
		return -1;
	}
	func_kernel<<<dim3(4096, 1, 1), dim3(512, 1, 1), 98304, stream>>>(Ct, Wt_desc, Xp);
	TILELANG_CHECK_LAST_ERROR("func_kernel");

	return 0;
}
