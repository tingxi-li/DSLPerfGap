"""Load two generations of vLLM's unquantized experts without server dependencies."""
import ast
import builtins
import contextlib
import functools
import json
import math
import os
import sys
import types
from types import SimpleNamespace as NS

import torch
import triton
import triton.language as tl

from .moe_build import folder, library, LAYERS
from .moe_route_build import route


class Torch:
    """Resolve only the original unquantized torch.ops._C registration."""
    def __init__(self,ops):
        self.ops=NS(_C=ops)

    def __getattr__(self,key):
        return getattr(torch,key)


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name=="vllm.model_executor.layers.fused_moe" and tuple(fromlist)==("get_config",):
        return NS(get_config=lambda:None)
    return builtins.__import__(name,globals,locals,fromlist,level)


def install(namespace,base,filename,names,owner=None,replace=None):
    path=base/(filename+".py")
    source=path.read_text()
    if replace is not None:
        old,new=replace
        assert source.count(old)==1
        source=source.replace(old,new)
    tree=ast.parse(source,filename=str(path))
    nodes=tree.body
    if owner:
        nodes,=[x.body for x in nodes if isinstance(x,ast.ClassDef) and x.name==owner]
    selected=[n for n in nodes if isinstance(n,ast.FunctionDef) and n.name in names]
    assert set(n.name for n in selected)==set(names), (filename,owner,names)
    tree.body=selected
    import __future__
    exec(compile(tree,str(path),"exec",flags=__future__.annotations.compiler_flag),namespace)


def nothing(*args,**kwargs):
    pass


class Pair:
    """Run public fused_experts_impl (#29354) or TritonExperts.apply (#39016)."""
    def __init__(self,pr,arm,ops=None):
        self.pr,self.arm=pr,arm
        self.base=base=folder(pr,arm)/LAYERS
        self.ops=ops=library(pr) if ops is None else ops
        module=types.ModuleType(f"_moe_{pr}_{arm}")
        sys.modules[module.__name__]=module
        env=NS(VLLM_TUNED_CONFIG_FOLDER=None,VLLM_BATCH_INVARIANT=False,
               VLLM_FUSED_MOE_CHUNK_SIZE=32768)
        current=NS(fp8_dtype=lambda:torch.float8_e4m3fn,is_rocm=lambda:False,
                   get_device_name=torch.cuda.get_device_name)
        namespace=vars(module)
        namespace.update(torch=Torch(ops),triton=triton,tl=tl,ops=ops,envs=env,
                         functools=functools,json=json,os=os,prod=math.prod,
                         __builtins__=dict(vars(builtins),__import__=safe_import),
                         __file__=str(base/"fused_moe.py"),current_platform=current,
                         round_up=lambda a,b:triton.cdiv(a,b)*b,
                         logger=NS(warning_once=nothing,info_once=nothing),
                         vllm_is_batch_invariant=lambda:False)
        self.ns=namespace
        names=["write_zeros_to_output","fused_moe_kernel","invoke_fused_moe_triton_kernel",
               "get_config_file_name","get_moe_configs","get_default_config","try_get_optimal_moe_config"]
        if pr==29354:
            # The original utility returns False under torch 2.8.
            namespace.update(disable_inplace=lambda:False)
            names.extend(["dispatch_fused_moe_kernel","_get_config_quant_dtype","fused_experts_impl"])
        elif arm=="new":
            names.append("_prepare_expert_assignment")
        install(namespace,base,"config",["_get_config_dtype_str"])
        install(namespace,base,"utils",["moe_kernel_quantize_input","_resize_cache"])
        install(namespace,base,"moe_align_block_size",["moe_align_block_size"])
        install(namespace,base,"fused_moe",names)
        if pr==39016:
            install(namespace,base,"fused_moe",["apply","workspace_shapes"],owner="TritonExperts")
            install(namespace,base,"modular_kernel",["moe_problem_size","adjust_N_for_activation"],
                    owner="FusedMoEExpertsModular")
            attrs=dict(use_int4_w4a16=False,use_int8_w8a16=False,use_int8_w8a8=False,
                       use_fp8_w8a8=False,config_name=lambda dtype:namespace["_get_config_dtype_str"](dtype))
            self.gated=NS(is_gated=True)
            self.experts=NS(quant_config=NS(**attrs),quant_dtype=None,
                            per_act_token_quant=False,block_shape=None,
                            w1_scale=None,w2_scale=None,w1_bias=None,w2_bias=None,
                            activation=lambda a,out,x:ops.silu_and_mul(out,x),
                            moe_sum=ops.moe_sum,adjust_N_for_activation=namespace["adjust_N_for_activation"])
            self.experts.moe_problem_size=functools.partial(namespace["moe_problem_size"],self.experts)
        self.variants={}

    def config(self,x,w1,w2,ids):
        m=ids.size(0)
        dtype=self.ns["_get_config_dtype_str"](x.dtype)
        return self.ns["try_get_optimal_moe_config"](w1.size(),w2.size(),ids.size(1),dtype,m)

    @contextlib.contextmanager
    def traced(self):
        target="invoke_fused_moe_triton_kernel"
        original=self.ns[target]
        log=[]

        def observe(*args,**kwargs):
            a,b=args[:2]
            ids,experts,post=args[6:9]
            config=args[11]
            valid=a.shape[0]*args[10]
            log.append(dict(assignment="direct" if ids is None else "grouped",
                            tokens=valid,padded=post.item(),m_tile=config["BLOCK_SIZE_M"],
                            k=a.shape[-1],n=b.shape[1],id_capacity=None if ids is None else ids.numel()))
            return original(*args,**kwargs)

        self.ns[target]=observe
        try:
            yield log
        finally:
            self.ns[target]=original

    def force(self,assignment):
        """New path, alter only the single size inequality in the host guard."""
        assert self.arm=="new" and assignment in ("direct","grouped")
        if assignment not in self.variants:
            pair=object.__new__(Pair)
            pair.__dict__.update(vars(self))
            pair.ns=dict(self.ns)
            allow=str(assignment=="direct")
            if self.pr==29354:
                old="tokens_in_chunk * top_k_num * SPARSITY_FACTOR <= global_num_experts"
                install(pair.ns,self.base,"fused_moe",["dispatch_fused_moe_kernel"])
                install(pair.ns,self.base,"fused_moe",["fused_experts_impl"],replace=(old,allow))
            else:
                old="num_tokens * top_k_num * 4 <= global_num_experts"
                install(pair.ns,self.base,"fused_moe",["_prepare_expert_assignment"],replace=(old,allow))
                install(pair.ns,self.base,"fused_moe",["apply"],owner="TritonExperts")
            self.variants[assignment]=pair
        return self.variants[assignment]

    def __call__(self,x,w1,w2,weights,ids):
        assert x.dtype==w1.dtype==w2.dtype==torch.bfloat16
        assert weights.dtype==torch.float32 and ids.dtype==torch.int32
        if self.pr==29354:
            return self.ns["fused_experts_impl"](x,w1,w2,weights,ids)
        assert self.pr==39016
        e,m,n,k,top=self.experts.moe_problem_size(x,w1,w2,ids)
        sizes=self.ns["workspace_shapes"](self.experts,m,n,k,top,e,e,None,self.gated)
        work1,work2,out=[x.new_empty(size) for size in sizes]
        self.ns["apply"](self.experts,out,x,w1,w2,weights,ids,self.gated,e,None,None,None,
                         work1,work2,None,False)
        return out


def paired(pr):
    lib=library(pr)
    return [Pair(pr,k,lib) for k in ("old","new")]

def router():
    ns=dict(ops=route(),torch=torch,rocm_aiter_ops=NS(is_fused_moe_enabled=lambda:False))
    install(ns,folder(29354)/LAYERS,"fused_moe",["vllm_topk_softmax","dispatch_topk_func","fused_topk"])
    return ns["fused_topk"]
