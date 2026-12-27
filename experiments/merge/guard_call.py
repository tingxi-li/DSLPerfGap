"""K4b. Match the native GPU call trace, then intervene inside whole model graphs."""
from collections import Counter,defaultdict
from contextlib import ExitStack
import ctypes as C
from functools import partial
import json
import struct
from unittest.mock import patch

import torch

from experiments.pilot.common import sync_time
from .aten_frame import digest
from .driver_graph import ParametersV2,checked,driver,launches
from .guard_assets import tag
from .guard_design import label,sites,use
from .joint_block import args


def symbols(pt):
    x=torch.ones(2,64,4,4,device="cuda")
    w=x.new_ones(64)
    b=x.new_zeros(64)
    table={}
    for side,op in pt.items():
        op(x,w,b,32,1e-5)
        sync_time()
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        out=op(x,w,b,32,1e-5)
        g.capture_end()
        g.instantiate()
        table[side],=[v["kernel"] for v in launches(g) if "RowwiseMomentsCUDAKernel" in v.get("kernel","")]
        del out
    assert len(set(table.values()))==2
    return table


def moments(graph,records):
    """Match captured arguments and edit only recorded FP32 moments kernels."""
    d=driver()
    d.cuGraphKernelNodeSetParams_v2.argtypes=[C.c_void_p,C.POINTER(ParametersV2)]
    handle=graph.raw_cuda_graph()
    cnt=C.c_size_t()
    checked(d.cuGraphGetNodes,handle,None,C.byref(cnt))
    nodes=(C.c_void_p*cnt.value)()
    checked(d.cuGraphGetNodes,handle,nodes,C.byref(cnt))
    types=(C.c_int64,C.c_uint32,C.c_void_p,C.c_void_p,C.c_void_p)
    cmd=launches(graph)
    assert len(cmd)==len(nodes)
    pending=defaultdict(list)
    for key,meta in records:
        pending[key].append(meta)
    out=[]
    for i,z in enumerate(cmd):
        if "RowwiseMomentsCUDAKernel" not in z.get("kernel",""):
            continue
        assert "float" in z["kernel"] or "IfE" in z["kernel"]
        pivot=nodes[i]
        p=ParametersV2()
        checked(d.cuGraphKernelNodeGetParams_v2,pivot,C.byref(p))
        values=args(p,types)
        group=pending[(z["kernel"],*values)]
        assert group and len({(e["original"],e["bx"]) for e in group})==1
        t=group.pop(0)
        assert z["grid"]==[t["rows"],1,1] and z["block"]==[t["original"],1,1]
        if t["edit"]:
            cells=[kind(v) for kind,v in zip(types,values,strict=True)]
            addresses=(C.c_void_p*len(cells))(*(C.addressof(u) for u in cells))
            p.args=C.cast(addresses,C.c_void_p)
            p.block[0]=t["bx"]
            checked(d.cuGraphKernelNodeSetParams_v2,pivot,C.byref(p))
            check=ParametersV2()
            checked(d.cuGraphKernelNodeGetParams_v2,pivot,C.byref(check))
            assert args(check,types)==values and (p.func,p.kern,p.ctx)==(check.func,check.kern,check.ctx)
            z["block"][0]=t["bx"]
        out.append(dict(**t,node=i,symbol=z["kernel"]))
    assert len(out)==len(records) and not any(pending.values())
    assert cmd==launches(graph)
    return sorted(out,key=lambda t:t["site"])


def record(graph,a,raw,expected):
    applied=moments(graph,raw) if raw else []
    cmd=launches(graph)
    lg=[v for v in cmd if "group_norm_forward_kernel" in v.get("kernel","")]
    if a.startswith("l_"):
        assert len(lg)==len(expected) and not raw
        assert sorted(v["grid"] for v in lg)==sorted([s["batch"],s["groups"],1] for s in expected)
    elif a!="stock":
        assert not lg and len(applied)==len(expected)
    # Preserve the multiset even if enumeration order changes.
    def sig(v):
        return digest(json.dumps(sorted(json.dumps(t,sort_keys=True) for t in v)))
    other=[z for z in cmd if "RowwiseMomentsCUDAKernel" not in z.get("kernel","")]
    return dict(pt=applied,lg=len(lg),n=len(cmd),all=sig(cmd),other=sig(other),
                types=dict(Counter(str(z["kind"]) for z in cmd)))


class Trial:
    def __init__(self,k,net,q,pt,liger,names):
        self.k,self.net,self.q,self.pt,self.liger=k,net,q,pt,liger
        self.sites=sites(q)
        self.symbols=names
        self.mods={m["name"]:net.get_submodule(m["name"]) for m in self.sites}
        self.time=torch.tensor([999],device="cuda")
        self.samples=[]
        self.plan=[]
        self.observed=[]
        self.capture=None

    def forward(self,x):
        if self.k=="unet":
            return self.net(x,self.time,return_dict=False)[0]
        return self.net(x)

    def trace(self,x):
        rows=[]
        slots={}
        def keep(name,m,inp):
            v=inp[0]
            s=tag(self.q,m,name,len(rows),v)
            prior=self.sites[len(rows)]
            assert all(prior[k]==value for k,value in s.items())
            key=(s["shape"],tuple(v.stride()),s["eps"],s["groups"],
                 prior["focus"],prior["pin"],prior["control"])
            if key not in slots:
                slots[key]=len(self.samples)
                buf=torch.empty_strided(v.size(),v.stride(),dtype=v.dtype,device=v.device).copy_(v)
                assert buf.data_ptr()%16==v.data_ptr()%16==0 and torch.equal(buf,v)
                self.samples.append((buf,s))
            rows.append(s)
            self.plan.append(dict(site=s["site"],slot=slots[key],stride=list(v.stride()),
                                  contiguous=v.is_contiguous(),dtype=str(v.dtype)))
        hooks=[m.register_forward_pre_hook(partial(keep,n)) for n,m in self.mods.items()]
        try:
            result=self.forward(x)
        finally:
            for h in hooks:
                h.remove()
        assert label(self.k,rows)==self.sites
        return result

    def local(self,a,s,v):
        m=self.mods[s["name"]]
        side,bx=use(s,a)
        v=v.contiguous()
        n,g=s["channels"],s["groups"]
        if side.startswith("l_"):
            y,_,mean,inv,_=self.liger[side[2:]](v,n,g,m.weight,m.bias,m.eps)
        else:
            y,mean,inv=self.pt[side](v,m.weight.contiguous(),m.bias.contiguous(),g,m.eps)
            if self.capture is not None:
                key=(self.symbols[side],s["span"],int.from_bytes(struct.pack("f",m.eps),"little"),
                     v.data_ptr(),mean.data_ptr(),inv.data_ptr())
                native=32 if side=="new" and s["warp"] else 512
                self.capture.append((key,dict(site=s["site"],side=side,bx=bx,original=native,
                    edit=int(a in ("reset","pin")),span=s["span"],rows=g*s["batch"])))
        return y,mean,inv

    def unit(self,a,s,x):
        name=s["name"]
        out=self.local(a,s,x)[0]
        m=self.mods[name]
        return m.act(m.drop(out)) if self.k=="bit" else out

    def full(self,a,x):
        if a=="stock":
            return self.forward(x)
        with ExitStack() as stack:
            for s in self.sites:
                stack.enter_context(patch.object(self.mods[s["name"]],"forward",partial(self.unit,a,s)))
            return self.forward(x)

    def make(self,a,x,site=None):
        fn=partial(self.full,a,x) if site is None else partial(self.local,a,site,x)
        for _ in range(3):
            fn()
        sync_time()
        self.capture=[]
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        y=fn()
        g.capture_end()
        launch=record(g,a,self.capture,self.sites if site is None else [site])
        self.capture=None
        g.instantiate()
        for v in ((y,) if site is None else y):
            v.fill_(torch.nan)
        g.replay()
        return g.replay,y,launch
