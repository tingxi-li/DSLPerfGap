"""Count CUDA Graph nodes using the runtime API. No performance counters."""
import ctypes as C
from functools import lru_cache


@lru_cache(maxsize=1)
def runtime():
    lib = C.CDLL("libcudart.so.12")
    lib.cudaGraphGetNodes.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t)]
    lib.cudaGraphNodeGetType.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
    return lib


def checked(status):
    if status != 0:
        raise RuntimeError("CUDA runtime return code "+str(status))


def node_types(f):
    import torch
    # The wrapper is already warm, with valid device buffers.
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = f()
    handle = graph.raw_cuda_graph()
    cuda = runtime()
    count = C.c_size_t(0)
    checked(cuda.cudaGraphGetNodes(handle, None, C.byref(count)))
    nodes = (C.c_void_p * count.value)()
    checked(cuda.cudaGraphGetNodes(handle, nodes, C.byref(count)))
    kinds = []
    for item in nodes:
        kind = C.c_int()
        checked(cuda.cudaGraphNodeGetType(item, C.byref(kind)))
        kinds.append(kind.value)
    return kinds
