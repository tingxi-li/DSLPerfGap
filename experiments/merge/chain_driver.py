"""Q. Serial child graphs with the original argument addresses and one launch."""
from contextlib import contextmanager
import ctypes as C
from functools import lru_cache,partial
from types import SimpleNamespace

from .driver_graph import checked,driver,launches


@lru_cache(maxsize=1)
def api():
    d=driver()
    handle=C.c_void_p
    out=C.POINTER(handle)
    n=C.c_size_t
    d.cuGraphCreate.argtypes=[out,C.c_uint]
    d.cuGraphAddChildGraphNode.argtypes=[out,handle,out,n,handle]
    d.cuGraphChildGraphNodeGetGraph.argtypes=[handle,out]
    d.cuGraphGetEdges.argtypes=[handle,out,out,C.POINTER(n)]
    d.cuGraphInstantiateWithFlags.argtypes=[out,handle,C.c_ulonglong]
    d.cuGraphLaunch.argtypes=[handle,handle]
    d.cuGraphExecDestroy.argtypes=[handle]
    d.cuGraphDestroy.argtypes=[handle]
    return d


@contextmanager
def chain(source,stream,length):
    d=api()
    original=launches(source)
    handle=C.c_void_p()
    checked(d.cuGraphCreate,C.byref(handle),0)
    try:
        nodes=[]
        for i in range(length):
            node=C.c_void_p()
            prev=C.byref(nodes[-1]) if nodes else None
            checked(d.cuGraphAddChildGraphNode,C.byref(node),handle,prev,int(i>0),source.raw_cuda_graph())
            nodes.append(node)
            inner=C.c_void_p()
            checked(d.cuGraphChildGraphNodeGetGraph,node,C.byref(inner))
            snap=launches(SimpleNamespace(raw_cuda_graph=lambda:inner.value))
            assert snap==original
        count=C.c_size_t()
        checked(d.cuGraphGetNodes,handle,None,C.byref(count))
        assert count.value==length
        checked(d.cuGraphGetEdges,handle,None,None,C.byref(count))
        assert count.value==length-1
        if length>1:
            a=(C.c_void_p*(length-1))()
            b=(C.c_void_p*(length-1))()
            checked(d.cuGraphGetEdges,handle,a,b,C.byref(count))
            assert set(zip(a,b))=={(x.value,y.value) for x,y in zip(nodes,nodes[1:])}
        executable=C.c_void_p()
        checked(d.cuGraphInstantiateWithFlags,C.byref(executable),handle,0)
        try:
            yield partial(checked,d.cuGraphLaunch,executable,stream)
        finally:
            checked(d.cuGraphExecDestroy,executable)
    finally:
        checked(d.cuGraphDestroy,handle)
