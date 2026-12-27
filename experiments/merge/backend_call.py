"""M2b. Substitute historical LMDeploy attention inside two pretrained Qwen decoders."""
from collections import Counter
from importlib import import_module
import json
from types import FunctionType
from unittest.mock import patch

import torch
from transformers import DynamicCache,masking_utils

from experiments.pilot.decode import tokens
from .backend_design import LIMITS,PAGE,assignment
from .lm_frame import digest
from .lm_inputs import signature
from .score_path_call import MaskTorch,cache


def evaluate(y,ref,scope):
    assert y.shape==ref.shape and y.dtype==ref.dtype==torch.float16
    gap=y.float()-ref.float()
    den=torch.linalg.vector_norm(ref.float()).clamp_min(1e-12)
    v=torch.stack((torch.linalg.vector_norm(gap)/den,gap.abs().max(),
                   (gap.abs()/(.03+.03*ref.float().abs())).max(),
                   (y.argmax()==ref.argmax()).float()))
    ok=bool(torch.isfinite(v).all())
    rel,ab,frac,pred=v.tolist() if ok else (None,)*4
    return dict(relative=rel,max_abs=ab,fraction=frac,
                top=bool(pred) if scope=="full" else None,exact=torch.equal(y,ref),
                finite=ok,valid=ok and rel<=LIMITS[scope])


def intervene(backend,p):
    attr="flash_attention_fwd" if p==3465 else "paged_attention_fwd"
    op=getattr(backend,attr)
    env=op.__globals__.copy()
    if p==3465:
        assert env["_kernel_meta_sm8x"](128,False)==(128,128,8,3)
        env["_kernel_meta_sm8x"]=lambda d,shared:(128,64,8,3)
    else:
        assert "_get_split_k" in env
        env["_get_split_k"]=lambda device,heads,batch:4
    setattr(backend,attr,FunctionType(op.__code__,env,op.__name__,op.__defaults__,op.__closure__))


def node_summary(cmds):
    slots=Counter()
    geom=Counter()
    unrelated=[]
    for z in cmds:
        if z["kind"]==0:
            assert z["kernel"] and not z["status"]
        name=z.get("kernel","")
        label=next((tag for sub,tag in (("_fill_kv_cache_kernel","write"),("_flatten_kv_cache","flat"),
                       ("_flash_prefill_fwd_kernel","flash"),("_fwd_grouped_split_kernel","paged"),
                       ("_reduce_split_kernel","reduce")) if sub in name),None)
        if label is None:
            unrelated.append(json.dumps(z,sort_keys=True))
            continue
        x,y,w=z["grid"]
        t,u,v=z["block"]
        assert (u,v)==(1,1)
        slots[label]+=1
        geom[f"{label}/{x}/{y}/{w}/{t}/{z['shared']}"]+=1
    return dict(calls=dict(slots),launch=dict(geom),other=digest("\n".join(sorted(unrelated))),nodes=len(cmds))


class Call:
    def __init__(self,net,q,bank,device="cuda"):
        self.device=device
        self.q=q
        self.net=net
        self.m=import_module(type(net.model.layers[0].self_attn).__module__)
        self.n=q["n"]
        self.count=q["q"]
        self.start=q["prefix"]
        self.layers=q["layers"]
        self.ids=torch.empty((1,self.count),dtype=torch.long,device=self.device)
        self.pos=torch.arange(self.start,self.n,device=self.device)
        self.mask=(torch.arange(self.n,device=self.device)[None]<=self.pos[:,None])[None,None]
        self.d=q["width"]
        self.kv=q["kv"]
        self.h=q["heads"]
        self.p=pr=q["pr"]
        self.legacy=None
        self.ops={}
        for arm in ("old","new","restore"):
            mod=bank[pr,"new" if arm=="restore" else arm]
            obj=mod.TritonAttentionImpl(num_heads=self.h,head_size=self.d,num_kv_heads=self.kv,scale=self.d**-.5)
            self.ops[arm]=obj
            if arm=="restore":
                intervene(obj,pr)
        self.capacity=cap=q["pages"]
        s=lambda x:torch.tensor([x],device=self.device,dtype=torch.int64)
        self.info=mod.TritonAttentionMetadata(is_decoding=self.count==1,
                   block_offsets=torch.arange(cap,device=self.device,dtype=torch.int32)[None],
                   q_start_loc=s(0),q_seqlens=s(self.count),kv_start_loc=s(0),
                   kv_seqlens=s(self.n),kv_flatten_size=self.n)
        self.pages=torch.empty((self.layers,2,cap,PAGE,self.kv,self.d),dtype=torch.float16,device=self.device)
        self.inputs=[torch.empty((self.count,h,self.d),dtype=torch.float16,device=self.device)
                     for h in (self.h,self.kv,self.kv)]
        self.trace={}

    @property
    def linear(self):
        return self.pages.flatten(2,3)

    def assign(self,document):
        seq=torch.tensor([document[:self.n]],dtype=torch.long,device=self.device)
        self.ids.copy_(seq[:,self.start:])
        src=cache(self.q,self.net,seq)
        if self.legacy is None:
            self.legacy=src
        else:
            for target,incoming in zip(self.legacy,src,strict=True):
                for a,b in zip(target,incoming,strict=True):
                    assert a.stride()==b.stride()
                    a.copy_(b)
        for i,tup in enumerate(self.legacy):
            for j,data in enumerate(tup):
                self.linear[i,j,:self.start].copy_(tokens(data))
        self.poison(17.)

    def poison(self,v):
        self.linear[:,:,self.start:].fill_(v)

    def prefix_ok(self):
        good=True
        for i,pair in enumerate(self.legacy):
            for j,z in enumerate(pair):
                good=good and torch.equal(self.linear[i,j,:self.start],z[0].transpose(0,1))
        return good

    def observe(self):
        saved=[]
        entry=self.m.ALL_ATTENTION_FUNCTIONS["sdpa"]
        def tap(mod,q,k,v,mask,**kwargs):
            y=entry(mod,q,k,v,mask,**kwargs)
            if mod.layer_idx==0:
                for x,z in zip(self.inputs,(q,k,v),strict=True):
                    x.copy_(tokens(z[:,:,-self.count:]))
                saved.append(y[0][0])
            return y
        with patch.object(self.m,"ALL_ATTENTION_FUNCTIONS",{"sdpa":tap}):
            ref=self.stock()
        context,=saved
        assert torch.equal(ref,self.stock())
        return ref,context

    def stock(self):
        past=DynamicCache.from_legacy_cache(self.legacy) if self.legacy else None
        with patch.object(masking_utils,"torch",MaskTorch()):
            return self.net(input_ids=self.ids,past_key_values=past,use_cache=True,logits_to_keep=1).logits

    def one(self,kind,i,q,k,v):
        assert tuple(q.shape)==(self.count,self.h,self.d)
        assert tuple(k.shape)==tuple(v.shape)==(self.count,self.kv,self.d)
        return self.ops[kind].forward(q,k,v,self.pages[i,0],self.pages[i,1],self.info)

    def local(self,arm):
        return self.one("old" if arm=="aa" else arm,0,*self.inputs)

    def full(self,arm):
        if arm=="stock":
            self.trace[arm]=[]
            return self.stock()
        order=assignment(arm,self.layers)
        seen=[]
        def attend(mod,q,k,v,attention_mask,**kwargs):
            i=mod.layer_idx
            assert kwargs.get("sliding_window") is None
            assert kwargs.get("scaling")==self.ops["old"].scale
            assert attention_mask is not None and attention_mask.shape==self.mask.shape
            seen.append(i)
            y=self.one(order[i],i,tokens(q),tokens(k),tokens(v))
            return y.unsqueeze(0),None
        with patch.object(self.m,"ALL_ATTENTION_FUNCTIONS",{"sdpa":attend}):
            y=self.net(input_ids=self.ids,position_ids=self.pos[None],cache_position=self.pos,
                       use_cache=False,attention_mask=self.mask,logits_to_keep=1).logits
        assert seen==list(range(self.layers))
        self.trace[arm]=list(order)
        return y

    def check_input(self):
        return signature((self.ids,*self.inputs,self.info.block_offsets,self.info.q_start_loc,
                       self.info.q_seqlens,self.info.kv_start_loc,self.info.kv_seqlens,self.pos,self.mask))
