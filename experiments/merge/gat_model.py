"""P. Explicit adapted GAT. Never import checkpoint code."""
from argparse import ArgumentParser
from collections import defaultdict
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from torch_geometric.nn import GATConv

from .gat_assets import ROOT,validate
from .gat_design import GRID,cases,grid
from .snap_sources import digest
from .stats import write_csv


class Raw(pickle.Unpickler):
    def find_class(self,module,name):
        known={("numpy.core.multiarray","_reconstruct"):np.core.multiarray._reconstruct,
               ("numpy","dtype"):np.dtype,("numpy","ndarray"):np.ndarray,
               ("collections","defaultdict"):defaultdict,("__builtin__","list"):list,
               ("scipy.sparse.csr","csr_matrix"):csr_matrix}
        return known[module,name]


def data():
    validate()
    def read(s):
        with (ROOT/("ind.cora."+s)).open("rb") as f:
            return Raw(f,encoding="latin1").load()
    sub=np.loadtxt(ROOT/"ind.cora.test.index",dtype=np.int64)
    assert np.array_equal(np.sort(sub),np.arange(1708,2708))
    def stack(x,y):
        t=np.concatenate([x,y])
        t[sub]=t[np.sort(sub)]
        return torch.from_numpy(t)
    x=stack(*[read(s).toarray() for s in ("allx","tx")]).float()
    y=stack(read("ally"),read("ty")).argmax(1)
    g=read("graph")
    pairs={(i,j) for i,adj in g.items() for j in adj}
    assert len(g)==2708 and pairs=={(j,i) for i,j in pairs}
    rows=np.array(sorted(pairs|{(i,i) for i in g}),dtype="<i8").T.copy()
    assert rows.shape==(2,13264) and x.shape==(2708,1433)
    x=x/x.sum(-1,keepdim=True).clamp(min=1)
    return x,y,rows,sub


def project(q,base):
    _,_,ij,sub=base
    queries=q["queries"]
    if q["sample"]=="Cora":
        ix=np.arange(queries,dtype="<i8")
        ids=ix
        if q["copies"]==1:
            a=ij
        else:
            a=np.concatenate([ij+2708*k for k in range(q["copies"])],axis=1)
    else:
        j=256*q["group"]
        ids=sub[j:j+queries].copy()
        ix=np.sort(ids)
        for _ in range(3):
            ix=np.unique(ij[1,np.isin(ij[0],ix)])
        a=ij[:,np.isin(ij[0],ix)&np.isin(ij[1],ix)]
        a=np.searchsorted(ix,a)
    target=np.searchsorted(ix,ids)
    assert np.array_equal(ix[target],ids)
    v=np.bincount(a[0],minlength=len(ix)).astype("<i8")
    assert v.min()>=1
    meta=dict(n=len(ix),m=a.shape[1],maximum=int(v.max()),counts=digest(v.tobytes()),
              ids=digest(ids.tobytes()),adj=digest(a.tobytes()))
    return meta,ix,a,v,target


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=GATConv(256,64,heads=4,add_self_loops=False)
        self.norm=nn.LayerNorm(256)

    def forward(self,x,adj):
        return x+F.elu(self.norm(self.conv(x,adj)))


class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj=nn.Linear(1433,256)
        self.blocks=nn.ModuleList(Block() for _ in range(3))
        self.out_norm=nn.LayerNorm(768)
        self.out_proj=nn.Linear(768,7)

    def forward(self,x,adj):
        x=self.input_proj(x)
        states=[]
        for b in self.blocks:
            x=b(x,adj)
            states.append(x)
        return self.out_proj(self.out_norm(torch.cat(states,dim=1)))


def model():
    validate()
    weights=torch.load(ROOT/"best_model.pt",weights_only=True,map_location="cpu")["model_state_dict"]
    m=Graph().eval()
    m.load_state_dict(weights,strict=True)
    return m


def verify(record):
    torch.set_num_threads(2)
    base=data()
    rows=[dict(index=i,**z,**project(z,base)[0]) for i,z in enumerate(cases())]
    if record:
        write_csv(GRID,rows)
    assert grid()==rows
    x,y,ij,sub=base
    with torch.inference_mode():
        f=model()
        result=f(x,torch.from_numpy(ij))
        pred=result.argmax(1)
        assert int((pred[140:640]==y[140:640]).sum())==406
        assert int((pred[sub]==y[sub]).sum())==808
        worst=0.
        for q in rows:
            if q["sample"]=="Cora":
                continue
            meta,ix,a,v,target=project(q,base)
            local=f(x[ix],torch.from_numpy(a))[target]
            real=result[ix[target]]
            worst=max(worst,float((local-real).abs().max()))
            torch.testing.assert_close(local,real,atol=2e-5,rtol=2e-5)
    print("Adapted Cora GAT, CPU validation 406/500, test 808/1000, subgraph max error",worst)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    verify(p.parse_args().record)
