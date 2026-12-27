"""CPU-only mapping of the K2b,c affine vectors to actual weight files."""
from argparse import ArgumentParser
from collections import defaultdict
from importlib.metadata import version
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

from .build import HERE
from .design import read
from .stats import write_csv

RECORD=HERE/"checkpoint_coordinates.csv"
FILES=HERE/"checkpoint_files.csv"
PANELS=("flat","family")
MODES=("default","assign","file","payload")


def samples():
    for panel in PANELS:
        key="id" if panel=="flat" else "model"
        ids=read(HERE/("flat_resources.csv" if panel=="flat" else "family_weights.csv"))
        for row in ids:
            if row["file"]!="config.json":
                yield panel,row[key],row


def ranges(path):
    with path.open("rb") as f:
        n=int.from_bytes(f.read(8),"little")
        assert 0<n<=path.stat().st_size-8
        text=f.read(n)
        raw=json.loads(text)
    raw.pop("__metadata__",None)
    offset=8+n
    count=0
    for low,high in sorted(x["data_offsets"] for x in raw.values()):
        assert low==count<=high
        count=high
    assert count+offset==path.stat().st_size
    return raw,offset


def record(panel,key,info):
    from safetensors import torch as safe
    import torch
    from . import family_assets,flat_assets
    from .models import directory
    site_list=[x for x in read(HERE/(panel+"_sites.csv")) if x["model"]==key]
    assert site_list
    base=dict(panel=panel,model=key,file=info["file"],sha=info["sha256"],size=info["size"],
              modules=len(site_list),packed=sum(int(x["exposed"]) for x in site_list))
    stamp={name:version(name) for name in ("torch","timm","safetensors")}
    if not info["file"].endswith(".safetensors"):
        return dict(**base,**stamp,status="other-format"),[]
    path=directory(key)/info["file"]
    assets=flat_assets if panel=="flat" else family_assets
    capture=[]
    raw={}
    def loading(*args,**kwargs):
        state=loader(*args,**kwargs)
        assert not raw
        raw.update(state)
        return state
    def handoff(net,state,*args,**kwargs):
        capture.append((net,dict(state)))
        return load(net,state,*args,**kwargs)
    loader=safe.load_file
    load=torch.nn.Module.load_state_dict
    with patch.object(safe,"load_file",loading),patch.object(torch.nn.Module,"load_state_dict",handoff):
        net=assets.network(key)
    state,=[s for m,s in capture if m is net]
    assert raw and path.stat().st_size==int(info["size"])
    header,start=ranges(path)
    assert set(header)==set(raw)
    whole=torch.from_file(str(path),shared=False,size=path.stat().st_size,dtype=torch.uint8)
    payload=whole[start:].clone()
    assert whole.data_ptr()%16==payload.data_ptr()%16==0
    native=dict(net.named_parameters())
    net.load_state_dict(state,strict=True,assign=True)
    rebound=dict(net.named_parameters())
    assert native.keys()==rebound.keys()
    ptr=defaultdict(list)
    for name,t in raw.items():
        lo,hi=header[name]["data_offsets"]
        assert hi-lo==t.numel()*t.element_size()
        ptr[(t.data_ptr(),hi-lo)].append(name)
    out=[]
    for z in site_list:
        w=int(z["width"])
        for tag in ("weight","bias"):
            name=z["name"]+"."+tag
            a,b,c=native[name],rebound[name],state[name]
            assert a.dtype==b.dtype==c.dtype==torch.float32 and a.shape==b.shape==c.shape==(w,)
            assert all(t.is_contiguous() for t in (a,b,c))
            assert torch.equal(a,b) and torch.equal(a,c)
            common=dict(panel=panel,model=key,name=z["name"],param=tag,width=w,ordinal=z["ordinal"],
                        packed=(int(z["gamma" if tag=="weight" else "beta"])%4)*4,
                        default=a.data_ptr()%16,assign=b.data_ptr()%16,
                        shared=int(b.data_ptr()==c.data_ptr()),value_count=w)
            matches=ptr[c.data_ptr(),w*4]
            if len(matches)!=1:
                out.append(dict(**common,status="transformed" if not matches else "ambiguous"))
                continue
            source=matches[0]
            lo,hi=header[source]["data_offsets"]
            assert header[source]["dtype"]=="F32" and not (lo%4 or start%4)
            for buf,shift in ((whole,start),(payload,0)):
                y=buf[shift+lo:shift+hi].view(torch.float32)
                assert torch.equal(y,a)
                assert y.data_ptr()%16==(lo+shift)%16
            out.append(dict(**common,status="mapped",raw=source,start=lo,end=hi,source_mod=c.data_ptr()%16,
                            file=(start+lo)%16,payload=lo%16))
    return dict(**base,**stamp,status="inspected",header=start,tensors=len(raw)),out


def examine(folder,reverse=False):
    import torch
    assert not torch.cuda.is_initialized() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    items=list(samples())
    docs,coords=[],[]
    with torch.no_grad():
        for p,k,t in reversed(items) if reverse else items:
            gc.collect()
            a,z=record(p,k,t)
            docs.append(a)
            coords.extend(z)
            print(k,a["status"],len(z),sum(x["status"]=="mapped" for x in z),flush=True)
    docs.sort(key=lambda t:(t["panel"],t["model"]))
    coords.sort(key=lambda t:(t["panel"],t["model"],int(t["ordinal"]),t["param"]))
    assert not torch.cuda.is_initialized()
    for target,data in ((FILES,docs),(RECORD,coords)):
        file=folder/target.name
        assert not file.exists()
        write_csv(file,data)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reverse",action="store_true")
    args=p.parse_args()
    examine(args.output,args.reverse)
