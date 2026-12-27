"""Local inputs and model identities for unflagged public admissions."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.metadata as metadata
import inspect
import os
from pathlib import Path
import subprocess
from .stats import write_csv
from .design import read
from .unflagged_plan import WEIGHTS,SOURCES,SITE_LIST,plan,ALL,TEXT
from . import nms_assets as vision

EXTRA=Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"other-models"
URL={"mobile2":"https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth",
     "srvgg":"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"}
SHA={"mobile2":"7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",
     "srvgg":"8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"}


def extra(model,fetch=False):
    link=URL[model]
    file=EXTRA/link.split("/")[-1]
    if fetch and not file.exists():
        file.parent.mkdir(parents=True,exist_ok=True)
        temp=file.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","4","--max-time","300",link,"-o",temp],check=True)
        assert vision.sha(temp)==SHA[model]
        temp.replace(file)
    assert vision.sha(file)==SHA[model]
    return file


def src():
    import torchvision.models.detection.ssd as ssd
    import torchvision.models.detection.ssdlite as lite
    from torchvision.models import mobilenetv2
    from transformers import TopPLogitsWarper
    for module in (ssd,lite,mobilenetv2,inspect.getmodule(TopPLogitsWarper)):
        pkg=module.__name__.split(".")[0]
        yield dict(module=module.__name__,sha256=vision.sha(module.__file__),version=metadata.version(pkg))


def fingerprints(fetch=False):
    for model in URL:
        f=extra(model,fetch)
        yield dict(model=model,url=URL[model],file=f.name,bytes=f.stat().st_size,sha256=SHA[model])


def network(model):
    import torch
    from torch import nn
    if model in ("lite","ssd"):
        net,transform=vision.initialize(model)
        return net.eval().requires_grad_(False),transform
    from torchvision import models
    from torchvision.transforms.functional import to_tensor
    state=torch.load(extra(model),map_location="cpu",weights_only=True)
    if model=="mobile2":
        assert models.MobileNet_V2_Weights.IMAGENET1K_V2.url==URL["mobile2"]
        net=models.mobilenet_v2(weights=None)
    else:
        # SRVGGNetCompact, official x4 general checkpoint at denoise strength 1.
        assert model=="srvgg"
        class SuperResolution(nn.Module):
            def __init__(self):
                super().__init__()
                self.body=nn.Sequential()
                for j in range(33):
                    self.body.append(nn.Conv2d(64 if j else 3,64,3,padding=1))
                    self.body.append(nn.PReLU(64))
                self.body.append(nn.Conv2d(64,48,3,padding=1))
                self.shuffle=nn.PixelShuffle(4)

            def forward(self,x):
                return self.shuffle(self.body(x))+nn.functional.interpolate(x,scale_factor=4,mode="nearest")
        net=SuperResolution()
        state=state["params"]
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False),to_tensor


def pixels(c,records,net,transform):
    import torch
    from torchvision.transforms.functional import resize,center_crop,normalize
    pool=vision.verify()[1]
    images=[vision.tensor(pool[v["slot"]],transform) for v in records]
    m=c["model"]
    if m in ("lite","ssd"):
        data=net.transform(images,None)[0].tensors
    else:
        n=c["length"]
        if m=="mobile2":
            images=[center_crop(resize(x,[232*n//224],antialias=True),[n,n]) for x in images]
            images=[normalize(x,[.485,.456,.406],[.229,.224,.225]) for x in images]
        else:
            images=[center_crop(resize(x,[n],antialias=True),[n,n]) for x in images]
        data=torch.stack(images)
    assert data.shape==(c["batch"],3,c["length"],c["length"])
    return data.contiguous()


def targets(net,model):
    from torch import nn
    if model in ("lite","ssd"):
        return {key:module for key,module in net.head.named_children()}
    if model=="mobile2":
        return {key:layer for key,layer in net.named_modules() if isinstance(layer,nn.Conv2d)
                and layer.groups==layer.in_channels==layer.out_channels and layer.bias is None}
    return {key:layer for key,layer in net.named_modules() if isinstance(layer,nn.PReLU)}


def predictions(net,m,x):
    if m not in ("lite","ssd"):
        return (net(x),)
    features=list(net.backbone(x).values())
    q=net.head(features)
    return q["cls_logits"],q["bbox_regression"]


def shapes():
    import torch
    torch.set_num_threads(2)
    seen=set()
    for p,key in ALL:
        if p in TEXT or key in seen:
            continue
        seen.add(key)
        net,tr=network(key)
        layers=targets(net,key)
        for size in sorted({x["length"] for x in plan(p,key,0)}):
            rec=[]
            def before(name):
                return lambda _module,args: rec.append((name,tuple(args[0].shape)))
            def after(name):
                def post(_module,args,value):
                    if value.size(-1)*value.size(-2)>1:
                        rec.append((name,tuple(value.shape)))
                return post
            hooks=[]
            for name,layer in layers.items():
                if key in ("lite","ssd"):
                    for i,part in enumerate(layer.module_list):
                        hooks.append(part.register_forward_hook(after(name+"."+str(i))))
                else:
                    hooks.append(layer.register_forward_pre_hook(before(name)))
            with torch.inference_mode():
                y=predictions(net,key,torch.zeros((2,3,size,size)))
                assert all(v.isfinite().all() for v in y)
            for h in hooks:
                h.remove()
            for j,(name,(b,ch,h,w)) in enumerate(rec):
                assert b==2
                yield dict(model=key,width=size,index=j,name=name,c=ch,h=h,w=w)


def main(args):
    for path,vals in ((WEIGHTS,list(fingerprints(args.fetch))),(SOURCES,list(src())),(SITE_LIST,list(shapes()))):
        if args.write:
            assert not path.exists()
            write_csv(path,vals)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in vals]
        print(path.name,len(vals))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--write",action="store_true")
    main(parser.parse_args())
