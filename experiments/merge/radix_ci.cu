// Replay an actual signed-key Catch2 test input on the calling stream.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <cstddef>
using T = KEY_T;

extern "C" __attribute__((visibility("default")))
int launch_test(bool descending,void* scratch,size_t* bytes,const T* input,T* output,
                size_t n,int begin,int end,cudaStream_t stream) {
    if (descending)
        return cub::DeviceRadixSort::SortKeysDescending(scratch,*bytes,input,output,n,begin,end,stream);
    return cub::DeviceRadixSort::SortKeys(scratch,*bytes,input,output,n,begin,end,stream);
}
