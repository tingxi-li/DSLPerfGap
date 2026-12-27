"""K4. Alter blockDim.x on a single node of a not-yet-instantiated CUDA graph."""
import ctypes as C
import struct

from .driver_graph import ParametersV2,checked,driver,launches
from .joint_design import THREADS


def args(p,types):
    assert p.args and not p.extra
    values=C.cast(p.args,C.POINTER(C.c_void_p))
    return [kind.from_address(values[i]).value for i,kind in enumerate(types)]


def replace(graph,x,mu,inv,width,eps,bx):
    before=launches(graph)
    ordinal,=[i for i,v in enumerate(before) if "RowwiseMomentsCUDAKernel" in v.get("kernel","")]
    node=before[ordinal]
    native=32 if width<512 else 512
    assert node["block"]==[native,1,1] and node["grid"]==[x.numel()//width,1,1]
    assert bx in THREADS
    d=driver()
    d.cuGraphKernelNodeSetParams_v2.argtypes=[C.c_void_p,C.POINTER(ParametersV2)]
    handle=graph.raw_cuda_graph()
    count=C.c_size_t()
    checked(d.cuGraphGetNodes,handle,None,C.byref(count))
    nodes=(C.c_void_p*count.value)()
    checked(d.cuGraphGetNodes,handle,nodes,C.byref(count))
    pivot=nodes[ordinal]
    p=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,pivot,C.byref(p))
    assert p.block[0]==native
    half=x.element_size()==2
    enc=struct.pack("e" if half else "f",eps)
    types=(C.c_int64,C.c_uint16 if half else C.c_uint32,C.c_void_p,C.c_void_p,C.c_void_p)
    observed=args(p,types)
    assert observed==[width,int.from_bytes(enc,"little"),x.data_ptr(),mu.data_ptr(),inv.data_ptr()]
    # The driver owns p.args. Supply separate stable copies when setting the parameters.
    cells=[kind(value) for kind,value in zip(types,observed,strict=True)]
    addresses=(C.c_void_p*len(cells))(*(C.addressof(u) for u in cells))
    p.args=C.cast(addresses,C.c_void_p)
    p.block[0]=bx
    checked(d.cuGraphKernelNodeSetParams_v2,pivot,C.byref(p))
    updated=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,pivot,C.byref(updated))
    assert args(updated,types)==observed
    assert (p.func,p.kern,p.ctx)==(updated.func,updated.kern,updated.ctx)
    node["block"][0]=bx
    assert launches(graph)==before
    return {"native":native,"chosen":bx,"checked_arguments":len(cells),"ordinal":ordinal}
