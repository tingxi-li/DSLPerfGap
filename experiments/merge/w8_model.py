"""Fused QKV and gate-up projections for the measured W8A8 inference path."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional

import torch

from experiments.pilot.common import load_py
from .models import directory
from .native_build import load_one, ROOT
from .w8_assets import verify
from .w8_build import TAG, FOLDER

GROUPS = (
    ("qkv", "self_attn", ("q_proj", "k_proj", "v_proj")),
    ("o", "self_attn", ("o_proj",)),
    ("gate_up", "mlp", ("gate_proj", "up_proj")),
    ("down", "mlp", ("down_proj",)),
)
VERSIONS = {"ancestor": (19233, "before"), "old": (20331, "before"), "new": (20331, "after")}


def load_model(key, device="cuda"):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_utils import no_init_weights

    files = verify(key)
    folder = directory(key)
    cfg = AutoConfig.from_pretrained(folder,local_files_only=True)
    source = cfg.quantization_config
    group, = source["config_groups"].values()
    assert source["format"] == "int-quantized" and source["ignore"] == ["lm_head"]
    assert group["targets"] == ["Linear"] and group["output_activations"] is None
    for field, strategy, dynamic in [("input_activations","token",True), ("weights","channel",False)]:
        spec = group[field]
        assert spec["strategy"] == strategy and spec["type"] == "int" and spec["num_bits"] == 8
        assert spec["symmetric"] and spec["dynamic"] == dynamic
    assert cfg.torch_dtype == torch.bfloat16
    del cfg.quantization_config
    with no_init_weights():
        net = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    state = {}
    for filename in sorted(folder.glob("*.safetensors")):
        assert filename.name in {r["file"] for r in files}
        part = load_file(str(filename),device="cpu")
        assert not part.keys() & state.keys()
        state.update(part)
    if cfg.tie_word_embeddings:
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
        assert torch.equal(state["lm_head.weight"],state["model.embed_tokens.weight"])
    modules = dict(net.named_modules())
    groups = {}
    for i in range(cfg.num_hidden_layers):
        for tag, module, parts in GROUPS:
            keys = [f"model.layers.{i}.{module}.{k}" for k in parts]
            weights, scales, biases, ops = [], [], [], []
            for name in keys:
                m = modules[name]
                assert isinstance(m,torch.nn.Linear)
                q, s = (state.pop(name+"."+suffix) for suffix in ("weight","weight_scale"))
                assert tuple(q.shape) == (m.out_features,m.in_features) and q.dtype == torch.int8
                assert s.shape == (m.out_features,1) and s.dtype == torch.bfloat16
                assert q.size(0)%16 == q.size(1)%16 == 0 and torch.isfinite(s).all()
                weights.append(q)
                scales.append(s.float())
                if m.bias is not None:
                    biases.append(state.pop(name+".bias"))
                m.register_parameter("weight",None)
                m.register_parameter("bias",None)
                ops.append(m)
            assert len(biases) in (0,len(parts))
            w = torch.cat(weights,0).to(device).T
            scale = torch.cat(scales,0).to(device)
            b = torch.cat(biases,0).to(device) if biases else None
            groups[i,tag] = NS(ops=ops,names=keys,w=w,scale=scale,bias=b,widths=[q.size(0) for q in weights])
    net.load_state_dict(state, strict=True, assign=True)
    net.tie_weights()
    net.to(device=device,dtype=torch.bfloat16).eval()
    assert all(p.dtype == torch.bfloat16 for p in net.parameters())
    return net, groups, files


def versions():
    def source(pr,side):
        return json.loads((ROOT/f"nx_{pr}_{side}"/"input.json").read_text())
    assert source(19233,"after") == source(20331,"before")
    return {a:source(*v) for a,v in VERSIONS.items()}


class Quant:
    """Use the original Python wrappers and direct bindings for the supported SM80 branch."""
    def __init__(self):
        self.functions = {arm:load_one(*v) for arm,v in VERSIONS.items()}
        self.gemm = load_py(TAG,Path((FOLDER/"so.txt").read_text())).gemm
        self.backend = NS(dynamic_scaled_int8_quant=self.quant,cutlass_scaled_mm=self.gemm)
        interface = NS(ops=NS(_C=self.backend))
        def torch_like(_,name):
            return getattr(torch,name)
        proxy = type("OpsProxy",(),{"__getattr__":torch_like,"ops":interface.ops})()
        ns = dict(torch=proxy, Optional=Optional, current_platform=NS(is_rocm=lambda:False))
        exec(compile((FOLDER/"ops.py").read_text(),"vllm._custom_ops","exec"),ns)
        self.ops = NS(**{k:ns[k] for k in ("cutlass_scaled_mm","scaled_int8_quant")})
        methods = dict(ops=self.ops, torch=torch, Optional=Optional)
        exec(compile((FOLDER/"method.py").read_text(),"CutlassScaledMMLinearKernel.apply_weights",
                     "exec"),methods)
        self.apply = methods["apply_weights"]
        self.context = NS(_get_weight_params=lambda layer:(layer.w,layer.scale,None,None,None))

    def quant(self, q, x, scale, azp):
        assert azp is None and x.ndim == 2 and x.is_contiguous() and x.dtype == torch.bfloat16
        self.functions[self.side](q,x,scale,None)

    def quantize(self, x, side):
        self.side = side
        q, s, _ = self.ops.scaled_int8_quant(x.contiguous())
        return q,s

    def project(self, layer, x, side):
        self.side = side
        return self.apply(self.context,layer,x,layer.bias)


class Chain:
    """Only the activation quantizer differs. Four physical GEMMs per decoder block."""
    def __init__(self, net, groups, backend):
        self.net, self.groups, self.backend = net, groups, backend
        self.callbacks = []
        for key, m in groups.items():
            for pos, op in enumerate(m.ops):
                op.forward = self.make(key,m,pos)
        self.plan = {}
        self.collect = False
        self.order = list(groups)
        self.middle = self.net.config.num_hidden_layers//2
        n = len(self.order)
        self.plans = {"old": {}, "aa": {}, "first": {self.order[0]:"new"},
                      "half": {c:"new" for c in self.order[:n//2]},
                      "all": {c:"new" for c in self.order}, "ancestor": {c:"ancestor" for c in self.order},
                      "ancestor_aa": {c:"ancestor" for c in self.order}}
        # Every width is sampled in the same block. qkv, o and gate_up
        # use D columns but inputs differ. down uses the intermediate width.
        self.selected = [(self.middle, tag) for tag,_,_ in GROUPS]
        self.inputs, self.pending = {}, {}

    def make(self,key,m,pos):
        def call(x):
            if pos:
                previous, ys = self.pending[key]
                assert previous is x
                if pos+1 == len(m.ops):
                    del self.pending[key]
                return ys[pos]
            assert key not in self.pending
            flat = x.reshape(-1,x.shape[-1])
            arg = self.plan.get(key,"old")
            if self.collect:
                self.callbacks.append((key, list(flat.shape), list(flat.stride()), arg))
                if key in self.selected:
                    self.inputs[key] = flat.detach().clone()
            y = self.backend.project(m,flat,arg)
            parts = y.view(*x.shape[:-1],-1).split(m.widths, dim=-1)
            if len(parts)>1:
                self.pending[key] = x, parts
            return parts[0]
        return call

    def run(self,step,arm="old",collect=False):
        self.collect = collect
        self.plan = self.plans[arm]
        if collect:
            self.callbacks.clear()
        try:
            result = step()
            assert not self.pending
            if collect:
                assert [key for key, *_ in self.callbacks] == self.order
                assert all(side == self.plan.get(key,"old") for key, _, _, side in self.callbacks)
            return result
        finally:
            self.plan, self.collect = {}, False

    def describe(self):
        return [dict(layer=key[0], projection=key[1], shape=shape, stride=stride,
                     out=self.groups[key].w.size(1), side=side)
                for key,shape,stride,side in self.callbacks]


def reference(x):
    # The device path computes a separately rounded multiply by 127/absmax.
    # Compute divisions using FP64 inputs, round each result to FP32.
    peak = x.float().abs().amax(dim=-1,keepdim=True)
    scale = (peak.double()/127.).float()
    inv = torch.where(peak==0,0.,(127./peak.double()).float())
    return (x.float()*inv).round().clamp(-128,127).to(torch.int8),scale


def cpu_test(key):
    from .w8_data import select_docs
    system = Chain(*load_model(key,device="cpu")[:2],backend=NS(
        project=lambda m,x,arm:torch.zeros((x.shape[0],m.w.shape[1]),dtype=x.dtype)))
    labels = [select_docs(key,i)[0] for i in range(3)]
    assert len({u[0] for group in labels for u in group}) == 18
    for arm in system.plans:
        word = torch.tensor([[111,28]],dtype=torch.long)
        y = system.run(lambda: system.net(input_ids=word,use_cache=False,logits_to_keep=1).logits,arm,True)
        assert torch.isfinite(y).all() and len(system.inputs) == 4
    print(key,len(system.callbacks),Counter(tuple(v) for _,v,_,_ in system.callbacks),
          system.net.config.vocab_size,flush=True)


if __name__ == "__main__":
    from .w8_assets import KEYS
    with torch.inference_mode():
        for key in KEYS:
            cpu_test(key)
