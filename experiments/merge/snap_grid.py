"""At fixed machine code and arguments, swap just the number of thread blocks."""
import ctypes as C

from .driver_graph import ParametersV2,checked,driver,launches
from .joint_block import args


def set_grid(graph,vectors,original,chosen):
    event,=launches(graph)
    assert event["grid"]==[original,1,1] and event["block"]==[512,1,1]
    assert "compute_cuda_kernel" in event["kernel"]
    d=driver()
    d.cuGraphKernelNodeSetParams_v2.argtypes=[C.c_void_p,C.POINTER(ParametersV2)]
    handle=graph.raw_cuda_graph()
    count=C.c_size_t(1)
    nodes=(C.c_void_p*1)()
    checked(d.cuGraphGetNodes,handle,nodes,C.byref(count))
    assert count.value==1
    p=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,nodes[0],C.byref(p))
    types=(C.c_void_p,C.c_void_p,C.c_void_p,C.c_int64)
    current=args(p,types)
    assert current==[x.data_ptr() for x in vectors]+[vectors[0].numel()]
    cells=[t(x) for t,x in zip(types,current,strict=True)]
    addresses=(C.c_void_p*len(cells))(*(C.addressof(x) for x in cells))
    p.args=C.cast(addresses,C.c_void_p)
    assert p.grid[0]==original and 1<=chosen<=2048
    p.grid[0]=chosen
    checked(d.cuGraphKernelNodeSetParams_v2,nodes[0],C.byref(p))
    u=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,nodes[0],C.byref(u))
    assert (p.func,p.kern,p.ctx)==(u.func,u.kern,u.ctx) and args(u,types)==current
    event["grid"][0]=chosen
    assert launches(graph)==[event]
    return [original,chosen,len(cells)]
