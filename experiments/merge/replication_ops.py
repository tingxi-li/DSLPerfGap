"""A100 matched inference operations in two additional projects."""
from contextlib import nullcontext
import ctypes as ct
from functools import partial
import hashlib
from pathlib import Path
import sys
from types import ModuleType

import torch

from experiments.pilot.common import load_py
from .bnb_build import source, so
from .replication_frame import REPOS

DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
# NormalFloat codebook from bitsandbytes. See csrc/kernels.cu in #1746.
NF4 = (-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
       -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
       .07958029955625534, .16093020141124725, .24611230194568634, .33791524171829224,
       .44070982933044434, .5626170039176941, .7229568362236023, 1.)
FP4 = (0., 1/192, 2/3, 1., 1/3, .5, 1/6, .25)


class Revision:
    def __init__(self, row, side):
        sha = row[side]
        repo = REPOS[row["repo"]][0]
        if row["repo"]=="fla":
            utils = ModuleType("fla.utils")
            utils.get_multiprocessor_count = lambda *a: torch.cuda.get_device_properties(0).multi_processor_count
            utils.input_guard = lambda f:f
            assert "fla.utils" not in sys.modules
            sys.modules["fla.utils"]=utils
            name = "l2norm" if int(row["pr"])==368 else "layernorm"
            f = source(repo,sha)/"fla"/"modules"/(name+".py")
            try:
                self.mod = load_py("pinned_"+name+"_"+sha[:12], f)
            finally:
                sys.modules.pop("fla.utils")
        else:
            f=so(sha)
            self.mod=ct.CDLL(str(f))
        self.hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()}

    @staticmethod
    def selected():
        return nullcontext()


def codebook(bits, device):
    vals = NF4 if bits=="nf4" else FP4+tuple(-x for x in FP4)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def unpack(q, scale, block, bits, dtype):
    lut = codebook(bits,q.device)
    # High nibble targets the even output position.
    idx = torch.stack((q>>4, q&15),dim=-1).reshape(-1,block)
    return (lut[idx.long()]*scale[:,None]).to(dtype).view(-1)


def dequant_call(mod, q, scale, out, block, bits):
    assert out.is_contiguous() and q.is_contiguous() and scale.is_contiguous()
    assert out.numel()==2*q.numel()==block*scale.numel() and out.numel()%1024==0
    assert out.numel()<2**31 and scale.dtype==torch.float32 and q.dtype==torch.uint8
    dtype={torch.float16:"fp16",torch.float32:"fp32",torch.bfloat16:"bf16"}[out.dtype]
    f=getattr(mod,"cdequantize_blockwise_"+dtype+"_"+bits)
    f.restype=None
    params=(None,ct.c_void_p(q.data_ptr()),ct.c_void_p(scale.data_ptr()),ct.c_void_p(out.data_ptr()),
            ct.c_int(block),ct.c_int(out.numel()),ct.c_void_p(torch.cuda.current_stream().cuda_stream))
    def run():
        # q, scale and output must stay alive while C is using their storage.
        _ = q,scale
        f(*params)
        return out
    return run


def make(pr, a, mod, side):
    dtype=DTYPES[a["typ"]]
    if pr==1746:
        n=a["n"]*a["k"]
        block,bits=a["block"],a["bits"]
        q=torch.randint(0,256,(n//2,),device="cuda",dtype=torch.uint8)
        if a["data"]=="zeros":
            q.fill_(119)
        scales=torch.rand(n//block,device="cuda",dtype=torch.float32)+.01
        y=torch.empty(n,device="cuda",dtype=dtype)
        return dequant_call(mod,q,scales,y,block,bits), partial(unpack,q,scales,block,bits,dtype)
    t,d=a["t"],a["d"]
    if pr==368:
        x=torch.randn(t,d,device="cuda",dtype=dtype)
        def reference():
            z=x.float()
            return (z/torch.sqrt((z*z).sum(-1,keepdim=True)+1e-6)).to(dtype)
        return partial(mod.l2norm_fwd,x,eps=1e-6),reference
    assert pr==371
    g=a["g"]
    x=torch.randn(t*g,d,device="cuda",dtype=dtype)
    w,b=(torch.randn(g*d,device="cuda") for _ in range(2))
    def norm():
        return mod.layer_norm_fwd(x,w,b,eps=1e-5,num_groups=g)[0]
    def ref():
        return torch.nn.functional.group_norm(x.view(t,g*d).float(),g,w,b,1e-5).to(dtype).view_as(x)
    return norm,ref
