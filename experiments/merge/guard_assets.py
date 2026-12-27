"""K4b. Census the stock CPU sites and preserve hashes of materialized requests."""
from argparse import ArgumentParser
import json

import torch

from .aten import fingerprint
from .guard_design import BATCH,IMAGES,MODELS,REPS,SIDE,SITES,grid,ids,label,noise
from .site_assets import images,vision_model
from .stats import write_csv


def frames(k,r,net):
    data={}
    b=max(BATCH)
    if k=="unet":
        data[32]=[torch.randn(b,3,32,32,generator=torch.Generator().manual_seed(noise(r,j)))
                  for j in range(REPS)]
    else:
        chosen=[ids(r,b,j) for j in range(REPS)]
        for side in sorted(set(q["height"] for q in grid(k) if not q["stress"])):
            _,data[side]=images(net,chosen,side)
    out={}
    for q in grid(k):
        h,w=q["height"],q["width"]
        for j in range(REPS):
            if q["stress"]:
                v=data[SIDE[k]][j]
                a=(SIDE[k]-160)//2
                b=(SIDE[k]-193)//2
                v=v[:,:,a:a+h,b:b+w].contiguous()
            else:
                v=data[h][j]
            out[q["index"],j]=v[:q["batch"]]
    return out


def tag(q,m,n,i,x):
    dims=list(x.shape)
    assert m.weight is not None and m.bias is not None
    return dict(**q,site=i,name=n,groups=m.num_groups,channels=m.num_channels,eps=m.eps,
                shape=json.dumps(dims),span=x[0].numel()//m.num_groups)


def inventory(k,net,samples):
    rows=[]
    calls=[]
    def record(name,m,inp):
        calls.append(tag(q,m,name,len(calls),inp[0]))
    hooks=[m.register_forward_pre_hook(lambda m,x,n=n:record(n,m,x)) for n,m in net.named_modules()
           if isinstance(m,torch.nn.GroupNorm)]
    try:
        for q in grid(k):
            calls.clear()
            x=samples[q["index"],0]
            if k=="unet":
                net(x,torch.tensor([999]),return_dict=False)
            else:
                net(x)
            rows.extend(label(k,calls))
    finally:
        for hook in hooks:
            hook.remove()
    return rows


@torch.no_grad()
def main(save):
    records,meta=[],[]
    torch.set_num_threads(3)
    for k in MODELS:
        net=vision_model(k)
        for r in range(3):
            batch=frames(k,r,net)
            if not r:
                raw=inventory(k,net,batch)
                meta.extend(raw)
                print(k,len(raw),sum(t["warp"] for t in raw),flush=True)
            for q in grid(k):
                for j in range(REPS):
                    x=batch[q["index"],j]
                    assert x.shape==(q["batch"],3,q["height"],q["width"]) and x.is_contiguous()
                    source=" ".join(map(str,ids(r,q["batch"],j))) if k!="unet" else str(noise(r,j))
                    records.append(dict(**q,run=r,request=j,source=source,sha=fingerprint(x)))
    if save:
        write_csv(SITES,meta)
        write_csv(IMAGES,records)
    else:
        from .design import read
        for path,rows in ((SITES,meta),(IMAGES,records)):
            assert read(path)==[{k:str(v) for k,v in x.items()} for x in rows]
    print("K4b",len(meta),len(records),flush=True)


if __name__=="__main__":
    opt=ArgumentParser()
    opt.add_argument("--record",action="store_true")
    main(opt.parse_args().record)
