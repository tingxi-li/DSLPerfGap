"""Read graph node metadata directly from the CUDA driver, outside timing.

A runtime handle lookup can fail for kernels submitted by other libraries.
Use the driver graph node API for all nodes, including our own operators.
"""
import ctypes as C
from functools import lru_cache


class ParametersV2(C.Structure):
    _fields_=[("func",C.c_void_p),("grid",C.c_uint*3),("block",C.c_uint*3),
              ("shared",C.c_uint),("args",C.c_void_p),("extra",C.c_void_p),
              ("kern",C.c_void_p),("ctx",C.c_void_p)]


@lru_cache(maxsize=1)
def driver():
    assert C.sizeof(ParametersV2)==72
    d=C.CDLL("libcuda.so.1")
    d.cuGraphGetNodes.argtypes=[C.c_void_p,C.POINTER(C.c_void_p),C.POINTER(C.c_size_t)]
    d.cuGraphNodeGetType.argtypes=[C.c_void_p,C.POINTER(C.c_int)]
    d.cuGraphKernelNodeGetParams_v2.argtypes=[C.c_void_p,C.POINTER(ParametersV2)]
    for fn in (d.cuFuncGetName,d.cuKernelGetName):
        fn.argtypes=[C.POINTER(C.c_char_p),C.c_void_p]
    return d


def checked(fn,*args):
    err=fn(*args)
    if err:
        raise RuntimeError(f"{fn.__name__} failed with CUDA driver error {err}")


def launches(graph):
    d=driver()
    handle=graph.raw_cuda_graph()
    count=C.c_size_t()
    checked(d.cuGraphGetNodes,handle,None,C.byref(count))
    nodes=(C.c_void_p*count.value)()
    checked(d.cuGraphGetNodes,handle,nodes,C.byref(count))
    assert len(nodes)==count.value
    result=[]
    for node in nodes:
        kind=C.c_int()
        checked(d.cuGraphNodeGetType,node,C.byref(kind))
        info={"kind":kind.value}
        if kind.value==0:
            p=ParametersV2()
            checked(d.cuGraphKernelNodeGetParams_v2,node,C.byref(p))
            name=C.c_char_p()
            if p.func:
                checked(d.cuFuncGetName,C.byref(name),p.func)
            else:
                assert p.kern
                checked(d.cuKernelGetName,C.byref(name),p.kern)
            assert name.value
            info.update(kernel=name.value.decode(),status=0,grid=list(p.grid),
                        block=list(p.block),shared=p.shared)
        result.append(info)
    assert any(z["kind"]==0 for z in result)
    return result
