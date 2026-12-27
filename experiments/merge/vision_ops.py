"""CPU-only inventory of actual operator invocations in the two pinned classifier panels."""
from argparse import ArgumentParser
from collections import Counter
from math import prod
from pathlib import Path

from .build import HERE
from .design import read
from .family_frame import selected
from .flat_assets import MODELS,PIXELS
from .stats import write_csv

SOURCE=HERE/"vision_ops.csv"


def imagesize(key):
    return PIXELS[key] if key in MODELS else int(selected()[key]["pixels"])


def roster():
    return [*MODELS,*selected()]


def pretrained(key):
    if key in MODELS:
        from .flat_assets import network
    else:
        from .family_assets import network
    return network(key)


def dims(t):
    return "x".join(map(str,t.shape))


def inventory(key):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    net=pretrained(key)
    positions=[]
    calls=[]
    ids=Counter()
    def enter(name):
        def tap(*args):
            positions.append(name)
        return tap
    def leave(name):
        def tap(*args):
            assert positions.pop()==name
        return tap
    hooks=[]
    for name,m in net.named_modules():
        hooks.extend([m.register_forward_pre_hook(enter(name)),m.register_forward_hook(leave(name))])

    class Inspect(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            y=func(*args,**(kwargs or {}))
            op=str(func)
            tag=op.split(".")[1]
            if tag not in ("index","index_select","gather","native_layer_norm","_softmax","topk","embedding",
                           "_scaled_dot_product_flash_attention_for_cpu","_log_softmax","prelu","_prelu_kernel","native_group_norm"):
                return y
            x=args[0]
            if not isinstance(x,torch.Tensor) or tag=="index" and op!="aten.index.Tensor":
                return y
            out=y[0] if isinstance(y,tuple) else y
            base=dict(model=key,source=positions[-1] if positions else "",name=op,ordinal=ids[op],shape=dims(x),
                      stride="x".join(map(str,x.stride())),dtype=str(x.dtype),contiguous=int(x.is_contiguous()),
                      output=dims(out),linear=int(out.is_contiguous()),eligible=0,op="",axis="",index="",precision="",
                      z="",w="",m="",n="",k="",inner="",eps="")
            ids[op]+=1
            if tag in ("index","index_select"):
                ind=args[1] if tag=="index" else [None]*(args[1]%x.ndim)+[args[2]]
                valid=[(i,z) for i,z in enumerate(ind) if z is not None]
                if len(valid)==1:
                    i,z=valid[0]
                    ok=(z.dtype in (torch.int64,torch.int32) and z.is_contiguous() and
                        i<x.ndim and x.is_contiguous() and out.is_contiguous())
                    if ok:
                        mi,ma=torch.aminmax(z)
                        mi,ma=int(mi),int(ma)
                        base.update(z=mi,w=ma)
                        ok=0<=mi<=ma<x.shape[i]
                    base.update(op="gather",axis=i,index=dims(z),precision=str(z.dtype),
                                eligible=int(ok),m=prod(x.shape[:i]),n=x.shape[i],k=z.numel(),
                                inner=prod(x.shape[i+1:]))
            if tag=="native_layer_norm":
                shape=args[1]
                w,b=args[2:4]
                eps=args[4] if len(args)>4 else 1e-5
                ok=(x.is_contiguous() and out.is_contiguous() and len(shape)==1 and w is not None and
                    b is not None and w.is_contiguous() and b.is_contiguous() and eps==1e-5)
                base.update(op="layer",eps=eps,eligible=int(ok),m=x.numel()//prod(shape),n=prod(shape))
            if tag in ("_softmax","_log_softmax"):
                i=args[1]%x.ndim
                base.update(op=tag[1:],axis=i,eligible=int(x.is_contiguous() and out.is_contiguous()),
                            m=prod(x.shape[:i]),n=x.shape[i],inner=prod(x.shape[i+1:]))
            calls.append(base)
            return y

    n=imagesize(key)
    with torch.no_grad(),Inspect():
        result=net(torch.zeros((1,3,n,n)))
    for hook in hooks:
        hook.remove()
    assert not positions and result.shape==(1,1000) and torch.isfinite(result).all()
    print(key,len(calls),Counter(c["op"] for c in calls if c["eligible"]),flush=True)
    return calls


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--out",type=Path,default=SOURCE)
    args=p.parse_args()
    calls=[c for key in roster() for c in inventory(key)]
    if args.write:
        write_csv(args.out,calls)
    assert read(args.out)==[{k:str(t) for k,t in r.items()} for r in calls]
