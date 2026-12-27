"""Read static device limits and edit an uninstantiated graph on owned copies of its arguments."""
import ctypes as C
from functools import lru_cache
from hashlib import sha256

from .driver_graph import ParametersV2,driver,checked


@lru_cache(maxsize=1)
def api():
    d=driver()
    pi=C.POINTER(C.c_int)
    ptr=C.c_void_p
    size=C.c_size_t
    d.cuCtxGetDevice.argtypes=[pi]
    d.cuDeviceGetAttribute.argtypes=[pi,C.c_int,C.c_int]
    d.cuKernelGetFunction.argtypes=[C.POINTER(ptr),ptr]
    d.cuFuncGetAttribute.argtypes=[pi,C.c_int,ptr]
    d.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes=[pi,ptr,C.c_int,size]
    d.cuFuncGetParamInfo.argtypes=[ptr,size,C.POINTER(size),C.POINTER(size)]
    d.cuGraphKernelNodeSetParams_v2.argtypes=[ptr,C.POINTER(ParametersV2)]
    return d


def integer(fn,*args):
    out=C.c_int()
    checked(fn,C.byref(out),*args)
    return out.value


def gpu():
    d=api()
    dev=integer(d.cuCtxGetDevice)
    return {k:integer(d.cuDeviceGetAttribute,index,dev) for k,index in
            dict(sm=16,max_threads=39,shared=81,registers=82,max_blocks=106).items()}


def read_node(handle):
    d=api()
    params=ParametersV2()
    checked(d.cuGraphKernelNodeGetParams_v2,handle,C.byref(params))
    return params


def function(params):
    if params.func:
        return params.func
    assert params.kern
    f=C.c_void_p()
    checked(api().cuKernelGetFunction,C.byref(f),params.kern)
    return f.value


def selection(g):
    d=api()
    handle=g.raw_cuda_graph()
    size=C.c_size_t()
    checked(d.cuGraphGetNodes,handle,None,C.byref(size))
    nodes=(C.c_void_p*size.value)()
    checked(d.cuGraphGetNodes,handle,nodes,C.byref(size))
    hits=[]
    for node in nodes:
        kind=C.c_int()
        checked(d.cuGraphNodeGetType,node,C.byref(kind))
        assert kind.value==0
        params=read_node(node)
        name=C.c_char_p()
        checked(d.cuFuncGetName,C.byref(name),function(params))
        if b"gatherTopK" in name.value:
            hits.append(node)
    node,=hits
    return node


@lru_cache(maxsize=None)
def attributes(f):
    d=api()
    return {k:integer(d.cuFuncGetAttribute,index,f) for k,index in
            dict(max_threads=0,static_shared=1,registers=4,max_dynamic=8,preference=9).items()}


@lru_cache(maxsize=None)
def capacity(f,threads,space):
    return integer(api().cuOccupancyMaxActiveBlocksPerMultiprocessor,f,threads,space)


def cutoff(f):
    a=0
    b=attributes(f)["max_dynamic"]
    assert capacity(f,512,a)==4 and capacity(f,512,b)<4,(attributes(f),capacity(f,512,a),capacity(f,512,b))
    while b-a>1:
        m=(a+b)//2
        if capacity(f,512,m)>=4:
            a=m
        else:
            b=m
    assert capacity(f,512,a-1)==4 and capacity(f,512,b)==3
    return a


@lru_cache(maxsize=None)
def sizes(f):
    result=[]
    for j in range(10):
        start,size=C.c_size_t(),C.c_size_t()
        checked(api().cuFuncGetParamInfo,f,j,C.byref(start),C.byref(size))
        assert 0<size.value<=4096
        result.append(size.value)
    assert all(result[j]==4 for j in (1,2,3,4,6,7,9))
    assert result[0]==result[5]==result[8]>8
    return result


def parameters(p):
    assert p.args and not p.extra
    pointers=C.cast(p.args,C.POINTER(C.c_void_p))
    return [C.string_at(pointers[j],k) for j,k in enumerate(sizes(function(p)))]


def edit(graph,space):
    node=selection(graph)
    p=read_node(node)
    f=function(p)
    threads=p.block[0]
    assert p.shared==0 and 0<=space<=attributes(f)["max_dynamic"]
    contents=parameters(p)
    if space:
        buffers=[C.create_string_buffer(q,len(q)) for q in contents]
        pointers=(C.c_void_p*len(buffers))(*(C.addressof(buf) for buf in buffers))
        p.args=C.cast(pointers,C.c_void_p).value
        p.shared=space
        checked(api().cuGraphKernelNodeSetParams_v2,node,C.byref(p))
    q=read_node(node)
    assert parameters(q)==contents and function(q)==f
    assert q.shared==space and tuple(p.block)==tuple(q.block) and tuple(p.grid)==tuple(q.grid)
    return dict(**attributes(f),dynamic=space,threads=threads,active=capacity(f,threads,space),
                sizes=sizes(f),args=sha256(b"".join(contents)).hexdigest(),identical=True)
