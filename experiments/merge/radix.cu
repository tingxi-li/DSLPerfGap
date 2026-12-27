// Small C ABI only. All device code and dispatch policies come from the
// matching unmodified CCCL tree. Select one key and length type per library.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh>
#include <cstdint>
#include <cstddef>
#include <type_traits>

using Key = KEY_T;
using Index = LENGTH_T;
#define ENTRY extern "C" __attribute__((visibility("default")))

template<class Value>
int policy(int* out) {
    using Offset = cub::detail::choose_offset_t<Index>;
    constexpr auto p = cub::detail::radix_sort::policy_selector_from_types<Key,Value,Offset>{}(
        cuda::compute_capability{8,0});
    out[0] = p.algorithm == cub::RadixSortAlgorithm::onesweep;
    out[1] = p.single_tile.threads_per_block;
    out[2] = p.single_tile.items_per_thread;
    out[3] = p.onesweep.threads_per_block;
    out[4] = p.onesweep.items_per_thread;
    out[5] = p.downsweep.radix_bits;
    out[6] = p.onesweep.radix_bits;
    out[7] = sizeof(Offset);
    return 0;
}

template<class Value>
int sort(void* tmp, size_t* bytes, const void* in, void* out, const void* vals, void* gathered,
         int64_t n, int begin, int end, cudaStream_t stream) {
    auto x = static_cast<const Key*>(in);
    auto y = static_cast<Key*>(out);
    if constexpr (std::is_same_v<Value,cub::NullType>) {
        return cub::DeviceRadixSort::SortKeys(tmp,*bytes,x,y,Index(n),begin,end,stream);
    } else {
        return cub::DeviceRadixSort::SortPairs(tmp,*bytes,x,y,static_cast<const Value*>(vals),
                                               static_cast<Value*>(gathered),Index(n),begin,end,stream);
    }
}

#ifdef WIDE_CONTROL
#define MORE_CASES(F)
#else
#define MORE_CASES(F) F(8,int8_t) F(16,int16_t) F(64,int64_t) F(128,__int128_t)
#endif
#define CASES(F) F(0,cub::NullType) F(32,int32_t) MORE_CASES(F)
ENTRY int launch_radix(int bits, void* tmp, size_t* bytes, const void* in, void* out, const void* vals,
                       void* gathered, int64_t n, int begin, int end, cudaStream_t stream) {
    #define LAUNCH(B,T) case B: return sort<T>(tmp, bytes, in, out, vals, gathered, n, begin, end, stream);
    switch (bits) { CASES(LAUNCH) default: return -1; }
}

ENTRY int get_policy(int bits, int* out) {
    #define QUERY(B,T) case B: return policy<T>(out);
    switch (bits) { CASES(QUERY) default: return -1; }
}
