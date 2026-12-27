"""K3b. Intercept only explicit eager softmax calls, preserve the cache API."""
from collections import Counter
import hashlib
import inspect
import json
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,DynamicCache,masking_utils

from .aten import TYPES
from .aten_frame import digest
from .score_path_assets import folder,model_record,definition
from .score_path_design import LIMITS,assignment,location
from .soft import apply


class MaskTorch:
    """Scope graph-safe zero creation to the Transformers mask helper."""
    def __getattr__(self,name):
        return getattr(torch,name)

    def tensor(self,value,*,device,dtype):
        assert isinstance(value,float) and value==0.0
        return torch.full((),0.0,device=device,dtype=dtype)


def model(k,dtype,device="cuda"):
    assert definition(k)==model_record(k)
    net=AutoModelForCausalLM.from_pretrained(folder(k),local_files_only=True,torch_dtype=TYPES[dtype]).eval()
    assert net.config._attn_implementation=="sdpa"
    return net.to(device)


def cache(q,net,tokens):
    net.config._attn_implementation="sdpa"
    if not q["prefix"]:
        return ()
    result=net(input_ids=tokens[:,:q["prefix"]],use_cache=True,logits_to_keep=1)
    values=result.past_key_values.to_legacy_cache()
    assert len(values)==q["layers"]
    for k,v in values:
        assert k.shape==v.shape==(1,q["kv"],q["prefix"],q["width"])
        assert k.dtype==v.dtype==TYPES[q["dtype"]]
    return values


def cache_hash(seq):
    h=hashlib.sha256()
    for parts in seq:
        for z in parts:
            h.update(z.contiguous().view(torch.uint8).cpu().numpy().data)
    return h.hexdigest()


def quality(y,ref,dtype):
    assert y.shape==ref.shape and tuple(y.shape[:2])==(1,1) and y.dtype==ref.dtype
    yr,ar,rr=LIMITS[dtype]
    a,b=y.double().flatten(),ref.double().flatten()
    diff=(a-b).abs()
    pa=torch.log_softmax(a,dim=0)
    pb=torch.log_softmax(b,dim=0)
    stats=torch.stack((diff.max(),torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(b).clamp_min(1e-30),
                       (diff/(ar+rr*b.abs())).max(),torch.sum(pb.exp()*(pb-pa)),
                       (torch.argmax(a)==torch.argmax(b)).double()))
    finite=bool(torch.isfinite(stats).all())
    err,norm,frac,kl,pred=stats.tolist() if finite else (None,)*5
    return dict(finite=finite,exact=torch.equal(y,ref),prediction=bool(pred),
                max_abs=err,relative=norm,fraction=frac,kl=kl,
                valid=finite and norm<=yr and frac<=1,
                strict=finite and norm<=yr/2 and frac<=.5)


class Forward:
    def __init__(self,net,q,ops,device="cuda"):
        self.net=net
        self.q=q
        self.ops=ops
        self.dtype=TYPES[q["dtype"]]
        self.empty=torch.empty(0,device=device,dtype=torch.float32)
        self.ids=torch.empty((1,q["q"]),device=device,dtype=torch.int64)
        self.legacy=None
        self.input=torch.empty((1,q["heads"],q["q"],q["n"]),dtype=self.dtype,device=device)
        self.promoted=torch.empty_like(self.input,dtype=torch.float32)
        self.trace={}

    def assign(self,tokens):
        assert tokens.shape==(1,self.q["n"])
        self.ids.copy_(tokens[:,self.q["prefix"]:])
        values=cache(self.q,self.net,tokens)
        if self.legacy is None:
            self.legacy=values
        else:
            for buffers,inputs in zip(self.legacy,values,strict=True):
                for old,new in zip(buffers,inputs,strict=True):
                    assert old.stride()==new.stride()
                    old.copy_(new)

    def network(self):
        # Construct a fresh wrapper around the same prefix. Native DynamicLayer
        # concatenation rebinds tensors on this wrapper alone.
        prefix=DynamicCache.from_legacy_cache(self.legacy) if self.legacy else None
        return self.net(input_ids=self.ids,use_cache=True,past_key_values=prefix,logits_to_keep=1).logits

    def original(self,mode):
        self.net.config._attn_implementation=mode
        return self.network()

    def endpoint(self,arm,x):
        p,a=arm
        return apply(self.ops[p][a],x,self.empty)

    def local(self,arm,phase):
        if phase=="kernel":
            return self.endpoint(location(arm),self.promoted)
        assert phase=="operator"
        return self.endpoint(location(arm),self.input.float()).to(self.dtype)

    def full(self,arm,remember=False):
        assert self.legacy is not None
        q=self.q
        default=arm.startswith("default")
        self.net.config._attn_implementation="sdpa" if default else "eager"
        calls=assignment(arm,q["layers"])
        if default:
            calls=assignment("a_new" if arm=="default_new" else "a_old",q["layers"])
        explicit,sdpa=[],[]
        softmax=F.softmax
        fused=F.scaled_dot_product_attention
        def point(x,dim=None,_stacklevel=3,dtype=None):
            assert dim==-1 and dtype==torch.float32 and x.dtype==self.dtype
            assert x.shape==self.input.shape and x.is_contiguous() and x.data_ptr()%16==0
            j=len(explicit)
            explicit.append(tuple(x.shape))
            if remember and j==0:
                self.input.copy_(x)
                self.promoted.copy_(x)
            if arm=="stock":
                return softmax(x,dim=dim,dtype=dtype)
            return self.endpoint(calls[j],x.float())
        def sdpa_call(query,key,value,*a,**kw):
            assert query.size(-2)==q["q"] and key.size(-2)==value.size(-2)==q["n"]
            sdpa.append(tuple(query.shape))
            return fused(query,key,value,*a,**kw)
        with patch.object(F,"softmax",point),patch.object(F,"scaled_dot_product_attention",sdpa_call), \
             patch.object(masking_utils,"torch",MaskTorch()):
            output=self.network()
        assert len(explicit)==(0 if default else q["layers"]) and len(sdpa)==(q["layers"] if default else 0)
        assert output.shape[:2]==(1,1)
        self.trace[arm]=dict(softmax=len(explicit),sdpa=len(sdpa))
        return output


def signature(commands):
    route=Counter()
    shapes=Counter()
    others=[]
    for z in commands:
        name=z.get("kernel","")
        label=next((v for t,v in (("softmax_warp_forward","persistent"),("cunn_SoftMaxForwardSmem","shared"),
                    ("cunn_SoftMaxForwardReg","register"),("cunn_SoftMaxForwardI","general")) if t in name),None)
        if label:
            route[label]+=1
            shapes[f'{label}/{z["block"][0]}/{z["shared"]}']+=1
        else:
            others.append(json.dumps(z,sort_keys=True))
    return dict(nodes=len(commands),routes=dict(route),geometry=dict(shapes),
                other=digest("\n".join(sorted(others))),
                missing=sum(not z.get("kernel") for z in commands if z["kind"]==0))


def metadata(net):
    mod=inspect.getmodule(net.__class__)
    return dict(source=digest(inspect.getsource(mod.eager_attention_forward)),
                model=digest(inspect.getsource(mod)),cache=digest(inspect.getsource(DynamicCache)),
                softmax=digest(inspect.getsource(F.softmax)))
