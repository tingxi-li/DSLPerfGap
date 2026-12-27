// Two public APIs consuming exactly the same rows of data. Compile once per
// revision/type/intervention. Keep valid lane results and no undefined outputs.
#include "selected.cuh"
#include <cub/warp/warp_reduce.cuh>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/functional>
#include <cuda/functional>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if OP == 1
using T = uint64_t;
using Op = cuda::std::bit_xor<>;
#elif OP == 2
using T = int64_t;
using Op = cuda::std::plus<>;
#else
using T = TYPE;
using Op = cuda::minimum<>;
#endif

using Word = cuda::std::conditional_t<sizeof(T)==8, uint64_t,
             cuda::std::conditional_t<sizeof(T)==4, uint32_t, uint16_t>>;

// Opaque register dependency. No PTX instruction, no clock or memory access.
template<class V>
__device__ __forceinline__ V opaque(V a) {
  auto u = cuda::std::bit_cast<Word>(a);
  if constexpr (sizeof(V)==8) asm volatile("" : "+l"(u));
  if constexpr (sizeof(V)==4) asm volatile("" : "+r"(u));
  if constexpr (sizeof(V)==2) asm volatile("" : "+h"(u));
  return cuda::std::bit_cast<V>(u);
}

template<int B, bool Resident>
__device__ __forceinline__ void reduce_rows(const T *input, T *output, int valid) {
  constexpr int N = B < 1 ? 1 : B;
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int row = N * (blockIdx.x * 8 + warp);
  using Batch = cub::WarpReduceBatched<T, N>;
  using Single = cub::WarpReduce<T>;
  using Storage = typename cuda::std::conditional_t<(B>0),Batch,Single>::TempStorage;
  __shared__ Storage tmp[8];
  cuda::std::array<T, N> a;
  #pragma unroll
  for (int i=0; i<N; ++i) a[i] = input[32*(row+i)+lane];
  T result{};
  #pragma unroll 1
  for (int k=0; k<(Resident ? 128 : 1); ++k) {
    if constexpr (Resident) {
      #pragma unroll
      for (int j=0; j<N; ++j) a[j]=opaque(a[j]);
    }
    if constexpr (B > 0) {
      cuda::std::array<T,1> out{};
      Batch(tmp[warp]).ReduceToStriped(a,out,Op{});
      if (lane<N) result=out[0];
    } else if constexpr (B == -2) {
      const bool tail=(lane+1==valid || lane==31);
      T r=Single(tmp[warp]).TailSegmentedReduce(a[0],tail,Op{});
      if (lane==0) result=r;
    } else if constexpr (B == -1) {
      T r=Single(tmp[warp]).Reduce(a[0],Op{},valid);
      if (lane==0) result=r;
    } else {
      T r=Single(tmp[warp]).Reduce(a[0],Op{});
      if (lane==0) result=r;
    }
    if constexpr (Resident) {
      if (lane<N) result=opaque(result);
      __syncwarp();
    }
  }
  if (lane<N) output[row+lane]=result;
}

#define SPECS(F) F(segment,-2) F(prefix,-1) F(full,0) F(b1,1) F(b2,2) F(b3,3) F(b4,4) \
                 F(b5,5) F(b6,6) F(b7,7) F(b8,8) F(b9,9) F(b16,16)

#define K(NAME,N) \
extern "C" __global__ void wr_##NAME##_1(const T *i, T *o, int len) {reduce_rows<N,false>(i,o,len);} \
extern "C" __global__ void wr_##NAME##_128(const T *i,T *o,int len) {reduce_rows<N,true>(i,o,len);}
SPECS(K)
#undef K

extern "C" __attribute__((visibility("default")))
int launch_warp(const T *i, T *o, int rows, int batch, int valid, int rounds, cudaStream_t s) {
  if (batch>0 && valid!=32) return -1;
  int blockrows=8*(batch>0 ? batch:1);
  if (rows%blockrows || valid<1 || valid>32 || !(rounds==128 || rounds==1)) return -2;
  int g=rows/blockrows;
  switch (batch) {
#define L(NAME,N) case N: \
    if (rounds==1) wr_##NAME##_1<<<g,256,0,s>>>(i,o,valid); \
    else wr_##NAME##_128<<<g,256,0,s>>>(i,o,valid); \
    break;
    SPECS(L)
#undef L
    default: return -3;
  }
  return cudaPeekAtLastError();
}
