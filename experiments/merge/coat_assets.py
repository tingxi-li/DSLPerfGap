"""Recreate a CPU census from pinned, digest-checked timm checkpoints."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess

from .coat_design import ALL, VERSION, SITES, entry, check, groups
from .design import read, write

BASE=Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"coat"


def verify(model,fetch=False):
    t=entry(model)
    path=BASE/t["model"]/t["file"]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix(".part")
        url="https://huggingface.co/"+t["repo"]+"/resolve/"+t["revision"]+"/"+t["file"]
        subprocess.run(["curl","-fsSL","--retry","4","--max-time","420",url,"-o",temp],check=True)
        assert sha256(temp.read_bytes()).hexdigest()==t["sha256"]
        temp.replace(path)
    assert path.stat().st_size==int(t["size"]) and sha256(path.read_bytes()).hexdigest()==t["sha256"]
    return path


def pretrained(model,fetch=False):
    import timm
    from timm.models.coat import checkpoint_filter_fn
    import torch
    assert timm.__version__==VERSION
    net=timm.create_model(entry(model)["model"],pretrained=False)
    weights=torch.load(verify(model,fetch),map_location="cpu",weights_only=True)
    net.load_state_dict(checkpoint_filter_fn(weights,net),strict=True)
    return net.eval().requires_grad_(False)


def census(model,fetch):
    import torch
    from timm.models.coat import FactorAttnConvRelPosEnc
    from torch.utils._python_dispatch import TorchDispatchMode
    net=pretrained(model,fetch)
    stack=[]
    calls=[]
    def enter(name):
        def record(*_args):
            stack.append(name)
        return record
    def leave(name):
        def record(*_args):
            assert stack.pop()==name
        return record
    for name,part in net.named_modules():
        if isinstance(part,FactorAttnConvRelPosEnc):
            part.register_forward_pre_hook(enter(name))
            part.register_forward_hook(leave(name))

    class Tracker(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            value=func(*args,**(kwargs or {}))
            if func==torch.ops.aten._softmax.default:
                x,dim,half=args
                assert dim==2 and not half and value.is_contiguous() and stack
                b,h,n,d=x.shape
                assert b==1 and h==8 and x.stride()[1:]==(d,3*h*d,1)
                gs=groups(h,n,d)
                calls.append(dict(model=model,site=len(calls),source=stack[-1],heads=h,n=n,d=d,
                                  full=int(h in gs),split=min(gs,default=0)))
            return value
    with torch.no_grad(), Tracker():
        t=int(entry(model)["pixels"])
        logits=net(torch.zeros(1,3,t,t))
        assert logits.shape==(1,1000) and torch.isfinite(logits).all()
    assert not stack and calls
    return calls


def main(args):
    import timm
    import torch
    assert timm.__version__==VERSION
    assert set(timm.list_models("coat_*",pretrained=True))=={entry(k)["model"] for k in ALL}
    torch.set_num_threads(2)
    rows=[]
    for key in ALL:
        data=census(key,args.fetch)
        print(key,len(data),sum(x["full"] for x in data),sorted({(x["n"],x["d"],x["split"]) for x in data}),flush=True)
        rows.extend(data)
    if args.freeze:
        assert not SITES.exists()
        write(SITES,rows)
    assert read(SITES)==[{k:str(v) for k,v in x.items()} for x in rows]
    print("eligible calls",check())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--fetch",action="store_true")
    main(p.parse_args())
