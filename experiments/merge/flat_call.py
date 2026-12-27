"""K2b. Rebind the actual parameter vector and exchange only registered LayerNorm calls."""
from collections import Counter
from contextlib import ExitStack,contextmanager
from functools import partial
import json
from unittest.mock import patch

import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters

from .aten_frame import digest
from .flat_design import (TOL,all_sites,arms,assignment,exposed,info,signature,take_flat,validate_sequence)
from .driver_graph import launches


class AddressBook:
    """No altered parameter values. Keep both sets of storage alive."""
    def __init__(self,key,net):
        self.net=net
        self.key=key
        self.params=dict(net.named_parameters())
        self.unaligned={f"{label}.{suffix}" for label,site in all_sites(key).items()
                        if int(site["exposed"]) for suffix in ("weight","bias")}
        self.own={name:x.detach() for name,x in self.params.items()}
        assert all(t.data_ptr()%16==0 for t in self.own.values())
        self.vector=parameters_to_vector(net.parameters())
        base=self.vector.data_ptr()
        width=self.vector.element_size()
        assert base%16==0 and width in (2,4)
        vector_to_parameters(self.vector,net.parameters())
        self.packed={name:x.detach() for name,x in self.params.items()}
        pos=0
        for name,v in self.packed.items():
            assert v.data_ptr()==base+pos*width and torch.equal(v,self.own[name])
            pos+=v.numel()
        assert pos==self.vector.numel()==int(info(key)["parameters"])
        assert len(self.packed)==int(info(key)["arrays"])
        for label,site in all_sites(key).items():
            for part,column in (("weight","gamma"),("bias","beta")):
                t=self.packed[f"{label}.{part}"]
                assert t.data_ptr()==base+width*int(site[column])
        self.use("native")

    def use(self,layout):
        changed=[]
        for label,p in self.params.items():
            flat=take_flat(layout,label in self.unaligned)
            buf=(self.packed if flat else self.own)[label]
            p.data=buf
            assert p.data_ptr()==buf.data_ptr()
            if flat:
                changed.append(label)
        return dict(layout=layout,packed=len(changed),affected=len(self.unaligned),
                    count=len(self.params),vector=self.vector.numel(),
                    digest=digest(json.dumps(changed)),address_match=True)

    def check(self):
        return all(torch.equal(self.own[k],x) for k,x in self.packed.items())


def score(y,ref,dtype):
    assert y.shape==ref.shape and ref.dtype==y.dtype
    a,b=y.float(),ref.float()
    err=(a-b).abs()
    atol,rtol=TOL[dtype]
    assert bool(torch.isfinite(err).all())
    match=int((y.argmax(-1)==ref.argmax(-1)).sum()) if y.ndim==2 and y.size(-1)==1000 else None
    return dict(max_abs=float(err.amax()),relative=float(torch.linalg.vector_norm(err)/
                torch.linalg.vector_norm(b).clamp_min(1e-12)),exact=bool(torch.equal(y,ref)),
                strict=bool((err<=1e-4+1e-4*b.abs()).all()),accepted=bool((err<=atol+rtol*b.abs()).all()),
                prediction=match)


def apply(op,x,m):
    return op(x.contiguous(),m.weight,m.bias,0,m.eps)[0]


def mod(x):
    return (x.data_ptr()//x.element_size())%4


class System:
    def __init__(self,book,ops,layout):
        self.key=book.key
        self.net=book.net
        self.ops=ops
        self.layout=layout
        target=all_sites(self.key)
        self.modules={k:m for k,m in self.net.named_modules() if k in target}
        assert list(self.modules)==list(target)
        self.stock={k:m.forward for k,m in self.modules.items()}
        self.tensors={}
        self.records=[]
        self.order=[]
        self.signatures={}
        self.selected={k:"old" for k in self.modules}

    def mark(self,arm):
        self.selected=assignment(self.key,self.order,self.layout,arm)

    def call(self,name,x):
        m=self.modules[name]
        choice=self.selected[name]
        if self.collect:
            self.order.append(name)
            config=all_sites(self.key)[name]
            assert x.shape[-1]==int(config["width"]) and m.eps==float(config["eps"])
            assert x.dtype==m.weight.dtype==m.bias.dtype
            row=dict(name=name,ordinal=len(self.records),shape=list(x.shape),stride=list(x.stride()),
                     contiguous=x.is_contiguous(),xmod=mod(x),wmod=mod(m.weight),bmod=mod(m.bias),eps=m.eps)
            assert row["xmod"]==0 and bool(row["wmod"] or row["bmod"])==exposed(self.key,name,self.layout)
            j=self.signatures.setdefault(signature(row),len(self.signatures))
            self.records.append(dict(**row,slot=j))
            if j not in self.tensors:
                v=torch.empty_strided(x.size(),x.stride(),device=x.device,dtype=x.dtype)
                v.copy_(x)
                self.tensors[j]=(m,v,name)
        if choice=="stock":
            return self.stock[name](x)
        return apply(self.ops[choice],x,m)

    @contextmanager
    def active(self,x):
        with ExitStack() as stack:
            for name,m in self.modules.items():
                stack.enter_context(patch.object(m,"forward",partial(self.call,name)))
            self.collect=True
            y=self.net(x)
            self.collect=False
            self.mark("old")
            assert len(self.order)==len(self.modules)
            assert torch.equal(y,self.net(x))
            yield

    def plan(self):
        alts={}
        for a in arms(self.key,self.layout):
            choices=assignment(self.key,self.order,self.layout,a)
            alts[a]=[k for k,name in enumerate(self.order) if choices[name]=="new"]
        return dict(sites=self.records,alternatives=alts)


def summarize(commands):
    kinds=Counter()
    others=[]
    for z in commands:
        text=z.get("kernel","")
        key=next((k for k in ("RowwiseMomentsCUDAKernel","LayerNormForwardCUDAKernel","vectorized_layer_norm_kernel")
                  if k in text),None)
        if key:
            kinds[key]+=1
        else:
            others.append(json.dumps(z,sort_keys=True))
    return dict(nodes=len(commands),vector=kinds["vectorized_layer_norm_kernel"],
                moments=kinds["RowwiseMomentsCUDAKernel"],affine=kinds["LayerNormForwardCUDAKernel"],
                missing=sum(not z.get("kernel") for z in commands if z["kind"]==0),
                other=digest("\n".join(sorted(others))))


def graph(fn,copies=1):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    for _ in range(copies):
        y=fn()
    g.capture_end()
    g.instantiate()
    cmd=summarize(launches(g))
    y.fill_(float("nan"))
    g.replay()
    assert torch.isfinite(y).all()
    return g.replay,y,cmd
