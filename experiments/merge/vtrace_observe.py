"""Observe actual dense operands while the unmodified pretrained classifier runs."""
from collections import Counter
from math import prod

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .framework_data import KIND
from .lm_inputs import signature
from .vtrace_design import select


def observe(net,x,model,dt,batch):
    selected=select(model,batch)
    wanted={(t["name"],t["ordinal"]):t for t in selected}
    events=[]
    found={}
    ids=Counter()
    stack=[]
    hooks=[]
    def enter(name):
        def tap(*a):
            stack.append(name)
        return tap
    def leave(name):
        def tap(*a):
            assert stack.pop()==name
        return tap

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            name=str(func)
            result=func(*args,**(kwargs or {}))
            if name not in ("aten.native_layer_norm.default","aten._softmax.default"):
                return result
            pos=ids[name]
            ids[name]+=1
            t=wanted.get((name,pos))
            a=args[0]
            op="layer" if "layer_norm" in name else "softmax"
            out=result[0] if op=="layer" else result
            na=-(len(args[1])) if op=="layer" else int(args[1])%a.ndim
            eps=(args[4] if len(args)>4 else 1e-5) if op=="layer" else None
            info=dict(name=name,source=stack[-1],pos=pos,op=op,shape=list(a.shape),
                      stride=list(a.stride()),dtype=str(a.dtype),output=str(out.dtype),mod=a.data_ptr()%256,
                      contiguous=a.is_contiguous(),dense=out.is_contiguous(),axis=na%a.ndim,eps=eps,
                      site=t["site"] if t else -1,status="outside")
            events.append(info)
            if t is None:
                return result
            reason=None
            feed=dict(x=a)
            expected=(t["m"]*batch,t["n"])
            if stack[-1]!=t["source"]:
                reason="source"
            elif na%a.ndim!=a.ndim-1 or (prod(a.shape[:-1]),a.size(-1))!=expected:
                reason="dimensions"
            elif op=="layer":
                if eps!=1e-5 or len(args[1])!=1 or len(args)<4 or any(q is None for q in args[2:4]):
                    reason="affine"
                else:
                    feed.update(scale=args[2],bias=args[3])
            elif bool(args[2]):
                reason="promotion"
            if not reason and any(z.dtype!=KIND[dt] for z in (*feed.values(),out)):
                reason="dtype"
            if not reason and not all(z.is_contiguous() for z in (*feed.values(),out)):
                reason="strides"
            if not reason and any(not bool(torch.isfinite(z).all()) for z in (*feed.values(),out)):
                reason="nonfinite"
            info["status"]=reason or "ok"
            if not reason:
                assert t["site"] not in found
                src={k:v.detach().clone() for k,v in feed.items()}
                src["x"]=src["x"].view(*expected,1)
                found[t["site"]]=src
            return result

    image=signature([x])
    ref=net(x)
    assert tuple(ref.shape)==(batch,1000)
    for name,module in net.named_modules():
        hooks.extend([module.register_forward_pre_hook(enter(name)),module.register_forward_hook(leave(name))])
    try:
        with Record():
            output=net(x)
    finally:
        for hook in hooks:
            hook.remove()
    assert not stack and image==signature([x])
    stable=torch.equal(ref,output) and bool(torch.isfinite(ref).all())
    return dict(image=image,logits=signature([ref]),observed=signature([output]),stable=stable,
                finite=bool(torch.isfinite(ref).all()),events=events),found if stable else {}
