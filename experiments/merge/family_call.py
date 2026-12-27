"""K2c. Use constant parameter storage and capture calls across both layouts."""
from contextlib import ExitStack,contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters

from .family_assets import info,sites
from .family_design import activation,choose
from .flat_call import mod


class Copies:
    """The module's parameters keep their identities. Both buffers are live."""
    def __init__(self,key,net):
        self.net=net
        self.key=key
        self.params=dict(net.named_parameters())
        self.orig={n:q.detach() for n,q in self.params.items()}
        assert all(x.data_ptr()%16==0 and x.dtype==torch.float32 for x in self.orig.values())
        self.vec=parameters_to_vector(net.parameters())
        assert self.vec.data_ptr()%16==0
        vector_to_parameters(self.vec,net.parameters())
        self.flat={n:q.detach() for n,q in self.params.items()}
        cursor=0
        for n,p in self.flat.items():
            assert p.data_ptr()==self.vec.data_ptr()+cursor*4
            cursor+=p.numel()
        assert cursor==self.vec.numel()==int(info(key)["parameters"])
        assert len(self.orig)==len(self.flat)==int(info(key)["arrays"])
        assert self.intact()
        self.use("native")

    def use(self,layout):
        assert layout in ("native","packed")
        buffers=self.orig if layout=="native" else self.flat
        for n,w in self.params.items():
            w.data=buffers[n]
            assert w.data_ptr()==buffers[n].data_ptr()
        self.layout=layout

    def intact(self):
        return all(torch.equal(x,self.flat[n]) for n,x in self.orig.items())


class Deploy:
    def __init__(self,net,key,ops):
        self.book=Copies(key,net)
        self.ops=ops
        self.net=net
        self.expected=sites(key)
        self.modules={k:v for k,v in net.named_modules() if k in self.expected}
        assert list(self.modules)==list(self.expected)
        self.stock={k:m.forward for k,m in self.modules.items()}
        self.record=None
        self.selected=None

    def set(self,arm):
        self.book.use(activation(arm))
        self.selected={n:self.ops[choose(arm,mod(m.weight) or mod(m.bias))] for n,m in self.modules.items()}

    def call(self,n,x):
        m=self.modules[n]
        if self.selected is None:
            return self.stock[n](x)
        post=x.contiguous()
        if self.record is not None:
            config=self.expected[n]
            assert x.shape[-1]==int(config["width"]) and m.eps==float(config["eps"])
            assert x.dtype==m.weight.dtype==m.bias.dtype==torch.float32
            for p,col in ((m.weight,"gamma"),(m.bias,"beta")):
                assert mod(p)==(int(config[col])%4 if self.book.layout=="packed" else 0)
            self.record.append(dict(name=n,shape=list(x.shape),stride=list(x.stride()),mod=mod(x),
                                    contiguous=x.is_contiguous(),postmod=mod(post),
                                    wmod=mod(m.weight),bmod=mod(m.bias)))
        return self.selected[n](post,m.weight,m.bias,0,m.eps)[0]

    @contextmanager
    def activate(self):
        with ExitStack() as stack:
            for n,m in self.modules.items():
                stack.enter_context(patch.object(m,"forward",partial(self.call,n)))
            yield

    def stock_output(self,x,layout):
        self.book.use(layout)
        self.selected=None
        return self.net(x)

    def trace(self,arm,x):
        self.set(arm)
        self.record=[]
        out=self.net(x)
        trace=self.record
        self.record=None
        return out,trace
