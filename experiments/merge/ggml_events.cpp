// Record only the two host API calls needed to distinguish capture and replay.
// The wrapped functions forward every argument and return the original code.
#include <cuda_runtime_api.h>
#include <atomic>

namespace {
std::atomic<int> begun(0);
std::atomic<int> played(0);
}

extern "C" {
cudaError_t __real_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    begun.fetch_add(1, std::memory_order_relaxed);
    return __real_cudaStreamBeginCapture(stream, mode);
}
cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    played.fetch_add(1, std::memory_order_relaxed);
    return __real_cudaGraphLaunch(graph, stream);
}
int merge_begun() {return begun.load(std::memory_order_relaxed);}
int merge_played() {return played.load(std::memory_order_relaxed);}
}
