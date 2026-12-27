"""Small exact-match adapters for pinned source. Fail closed on drift."""
import re

PREAMBLE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <utility>
#include <cfloat>
#include <cassert>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstring>
#if TRACE
// Single stream, one instrumented call at a time, outside captured timings.
// Layout: one SM ID+1 per working block, then loop visits by physical thread (L).
static __device__ int* trace_buf;
static __device__ __forceinline__ unsigned int cta_number(){
    return blockIdx.x + gridDim.x * blockIdx.y;
}
static __device__ __forceinline__ void record_block(){
    if(threadIdx.x==0 && threadIdx.y==0 && threadIdx.z==0){
        unsigned sid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
        trace_buf[cta_number()] = 1+sid;
    }
}
#define ENTER record_block()
#define HIT (++trace_buf[gridDim.x*gridDim.y + cta_number()*blockDim.x + threadIdx.x])
#define STEP do { if(threadIdx.x==0 && threadIdx.y==0) ++trace_buf[gridDim.x*gridDim.y+cta_number()]; } while(0)
#else
#define ENTER ((void)0)
#define HIT ((void)0)
#define STEP ((void)0)
#endif
"""

OPEN = r"""
extern "C" int replay_step(int arm, int m, int n, int slot, int width,
                           void** v, int* hist, cudaStream_t stream){
#if TRACE
    if(!hist) return -1;
    auto err = cudaMemcpyToSymbol(trace_buf, &hist, sizeof(hist));
    if(err != cudaSuccess) return err;
#else
    if(hist) return -2;
#endif
"""
CLOSE = """
    return (int)cudaGetLastError();
}
"""


def part(s, start, end):
    i = s.index(start)
    return s[i:s.index(end, i+len(start))]


def edit(s, *pairs):
    for p in pairs:
        old, new = p[:2]
        count = p[2] if len(p) > 2 else 1
        assert s.count(old) == count, (old, s.count(old), count)
        s = s.replace(old, new)
    return s


def fun(s, start):
    """All selected top-level definitions end with an unindented brace."""
    i = s.index(start)
    end = re.search(r"^}\s*$", s[i:], flags=re.M)
    assert end
    return s[i:i+end.end()].rstrip()


def wrap(label, text):
    return "\nnamespace "+label+" {\n" + text.replace('extern "C" ', '') + "\n}\n"


def enter(s):
    return s.replace("{", "{\n    ENTER;", 1)


def body(s, start):
    return s[s.index(start):s.rindex("}")].rstrip()


def row_loop(signature, task, shared=""):
    # Slot and width divide 32. The grid always assigns an integer number of
    # complete warps to the last iteration. Every lane joins the exchanges.
    return (f"__global__ void assign({signature}, int mRows, unsigned slot, unsigned width){{\n" +
            shared + """
    unsigned lane = threadIdx.x % slot;
    for (unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / slot;
         row < (unsigned)mRows; row += blockDim.x * gridDim.x / slot) {
        ENTER;
""" + task + """
    }
}
""")


def join(old, new, ctrl, host, header=""):
    return (PREAMBLE + header + wrap("parent", old) + wrap("landing", new)
            + wrap("adapted", ctrl) + OPEN + host + CLOSE)
