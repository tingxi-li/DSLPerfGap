"""Bind a pair of resolved launches to the original wrapper's own fixed buffer pool."""
from functools import partial
from itertools import cycle
from unittest.mock import patch

import torch
from triton.backends.nvidia.driver import CudaLauncher


def descriptor(x):
    return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),alignment=x.data_ptr()%128)


def raw(fn):
    launch=CudaLauncher.__call__
    trace=[]

    def record(instance,*args):
        trace.append((instance,args))
        return launch(instance,*args)

    with patch.object(CudaLauncher,"__call__",record):
        result=fn()
    assert len(trace)==2
    return trace,result


def report(trace,known):
    slots={id(x):i for i,x in enumerate(known)}
    assert len(slots)==len(known)
    table=[]
    for _,arguments in trace:
        x,y,z,stream,backend,*args=arguments
        assert stream==torch.cuda.current_stream().cuda_stream and backend
        fields=[]
        for v in args:
            if torch.is_tensor(v):
                assert id(v) in slots
                fields.append(dict(slot=slots[id(v)]))
            else:
                assert v is None or type(v) in (int,str,bool,tuple)
                fields.append(v)
        table.append(dict(grid=[x,y,z],fields=fields))
    return table


def bind(p,original,args):
    buffers=[]

    def allocate(*a,**kw):
        t=torch.empty(*a,**kw)
        buffers.append(t)
        return t

    trial=original(alloc_func=allocate)
    assert len(buffers)==(4 if p==1675 else 5)
    assert all(a is b for a,b in zip(trial,buffers[-2:],strict=True))
    available=cycle(buffers)

    def reuse(*a,**kw):
        return next(available)

    pooled=partial(original,alloc_func=reuse)
    default,_=raw(original)
    fixed,outputs=raw(pooled)
    assert all(a is b for a,b in zip(outputs,buffers[-2:],strict=True))
    assert all(a is b for (a,_),(b,_) in zip(default,fixed,strict=True))
    # Compare actual launcher metadata and arguments, excluding buffer identity.
    for (_,x),(_,y) in zip(default,fixed,strict=True):
        for a,b in zip(x,y,strict=True):
            if torch.is_tensor(a):
                assert descriptor(a)==descriptor(b)
                if any(a is t for t in args):
                    assert a is b
            else:
                assert a==b
    assert len({x.data_ptr() for x in (*args,*buffers)})==len(args)+len(buffers)
    meta=dict(calls=report(fixed,(*args,*buffers)),args=[descriptor(x) for x in args],
              buffers=[descriptor(x) for x in buffers],match=True)
    first,second=[partial(CudaLauncher.__call__,fn,*fields) for fn,fields in fixed]

    def bound():
        first()
        second()
        return outputs

    return pooled,bound,buffers,meta


def poison(values):
    for x in values:
        x.fill_(float("nan") if x.is_floating_point() else -1)
