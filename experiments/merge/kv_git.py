"""First-parent and merged #16828 dispatchers, exact cache writers and controls."""
import ast
import logging
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from experiments.pilot.common import load_py
from experiments.pilot.assets import digest
from experiments.pilot.kv import LAYOUTS, run_op
from . import attention_scope as scope
from .gems_loader import namespace
from .kv_git_build import BEFORE, AFTER, DIR, TAG, read, save, sha
from .lineage_loader import Platform, Capability


def method(code, cls, name, env):
    class_node, = [x for x in ast.parse(code).body if isinstance(x, ast.ClassDef) and x.name == cls]
    target, = [x for x in class_node.body if isinstance(x, ast.FunctionDef) and x.name == name]
    raw = dedent("".join(code.splitlines(keepends=True)[target.lineno-1:target.end_lineno]))
    ns = dict(env)
    exec(compile("from __future__ import annotations\n"+raw, f"{cls}.{name}", "exec"), ns)
    return ns[name]


class Git:
    def __init__(self, cpu=False):
        self.hashes = {}
        self.writer = load_py(TAG, Path((DIR/"so.txt").read_text().strip()))
        self.hashes["cache"] = digest(Path((DIR/"so.txt").read_text().strip()))
        def get(rev, path):
            text = read(rev, path)
            self.hashes[rev+":"+path] = sha(text)
            return text

        def stub(name, **items):
            m = namespace(name, DIR/"pinned")
            vars(m).update(items)
        if cpu:
            cap, sms = (8, 0), 108
        else:
            cap = torch.cuda.get_device_capability()
            sms = torch.cuda.get_device_properties(0).multi_processor_count
        platform = Platform(cap, sms)
        platform.has_device_capability = lambda n: cap >= divmod(n, 10)
        # These are platform and package shims only. The attention and cache
        # implementations, dispatch tests and strides are from the Git pair.
        assert "vllm" not in sys.modules
        stub("vllm", _custom_ops=self.writer)
        stub("vllm.logger", init_logger=logging.getLogger)
        stub("vllm.triton_utils", tl=tl, triton=triton)
        stub("vllm.platforms", current_platform=platform)
        stub("vllm.platforms.rocm", use_rocm_custom_paged_attention=lambda *a, **kw: False)
        stub("vllm.attention")
        stub("vllm.attention.ops")

        def load(rev, key):
            p = DIR/"pinned"/(key+".py")
            save(p, get(rev, "vllm/attention/ops/"+p.name))
            return load_py("vllm.attention.ops."+key, p)
        self.context = load(BEFORE, "prefix_prefill").context_attention_fwd
        self.old = load(BEFORE, "chunked_prefill_paged_decode").chunked_prefill_paged_decode
        self.new = load(AFTER, "triton_unified_attention").unified_attention
        page = get(BEFORE, "vllm/attention/ops/paged_attn.py")
        methods = SimpleNamespace(**{name: method(page, "PagedAttention", name,
                                                 dict(torch=torch, ops=self.writer))
                                     for name in ("split_kv_cache", "write_to_paged_cache")})
        self.split = methods.split_kv_cache
        proxy = SimpleNamespace(ops=SimpleNamespace(_C_cache_ops=self.writer))
        self.dispatch = {}
        for arm, rev in (("old", BEFORE), ("new", AFTER)):
            body = get(rev, "vllm/v1/attention/backends/triton_attn.py")
            self.dispatch[arm] = method(body, "TritonAttentionImpl", "forward",
                                        dict(PagedAttention=methods, torch=proxy,
                                             chunked_prefill_paged_decode=self.old, unified_attention=self.new))
        self.operators = dict(source=self.read_old, target=self.read_new)

    def write(self, args, key, value, arm, slots):
        _, nk, nv = LAYOUTS[arm]
        k, v = args["key_cache_paged"], args["value_cache_paged"]
        if nk == nv:
            if nk:
                fn = self.writer.reshape_and_cache_flash
                k, v = args["key_cache"], args["value_cache"]
            else:
                fn = self.writer.reshape_and_cache
        elif nk:
            fn = self.writer.only_key
            k = args["key_cache"].view_as(k)
        else:
            fn = self.writer.only_value
            v = args["value_cache"].view_as(v)
        fn(key, value, k, v, slots, "auto", args["k_scale"], args["v_scale"])

    def read_old(self, **x):
        self.old(query=x["query"], key=x["key"], value=x["value"], output=x["output_source"],
                 kv_cache_dtype="auto", key_cache=x["key_cache_paged"], value_cache=x["value_cache_paged"],
                 block_table=x["block_tables"], query_start_loc=x["cu_seqlens_q"],
                 seq_lens=x["seqused_k"], max_seq_len=x["max_seqlen_k"], max_query_len=x["max_seqlen_q"],
                 k_scale=x["k_scale"], v_scale=x["v_scale"], alibi_slopes=None,
                 sliding_window=-1, sm_scale=x["softmax_scale"])
        return x["output_source"]

    def read_new(self, **x):
        descale_shape = (x["seqused_k"].size(0), x["key"].size(1))
        self.new(q=x["query"], k=x["key_cache"], v=x["value_cache"], out=x["output_target"],
                 cu_seqlens_q=x["cu_seqlens_q"], max_seqlen_q=x["max_seqlen_q"],
                 seqused_k=x["seqused_k"], max_seqlen_k=x["max_seqlen_k"],
                 softmax_scale=x["softmax_scale"], causal=True, window_size=(-1, -1),
                 block_table=x["block_tables"], softcap=0., q_descale=None,
                 k_descale=x["k_scale"].expand(descale_shape),
                 v_descale=x["v_scale"].expand(descale_shape), alibi_slopes=None)
        return x["output_target"]

    def combined(self, x, backing, slots, arm):
        obj = SimpleNamespace(kv_cache_dtype="auto", use_irope=False, alibi_slopes=None,
                              sliding_window=(-1,-1), scale=x["softmax_scale"], logits_soft_cap=0.,
                              num_kv_heads=x["key"].size(1), head_size=x["key"].size(-1))
        layer = SimpleNamespace(_k_scale=x["k_scale"], _v_scale=x["v_scale"])
        metadata = SimpleNamespace(num_actual_tokens=x["query"].size(0), slot_mapping=slots,
                                   use_cascade=False, query_start_loc=x["cu_seqlens_q"],
                                   seq_lens=x["seqused_k"], max_query_len=x["max_seqlen_q"],
                                   max_seq_len=x["max_seqlen_k"], block_table=x["block_tables"])
        return self.dispatch[arm](obj, layer, x["query"], x["key"], x["value"],
                                  backing[arm], metadata, torch.empty_like(x["query"]))


def views(git, layer, init=False):
    shape = layer["key_cache"].shape
    assert len(shape) == 4
    b, _, h, d = shape
    backing = {arm: layer["key_cache"].new_empty((2,*shape)) for arm in ("old","new")}
    a, z = git.split(backing["old"], h, d)
    k, v = backing["new"].unbind()
    for name, slot in dict(key_cache=k, value_cache=v, key_cache_paged=a, value_cache_paged=z).items():
        assert slot.shape == layer[name].shape
        if init:
            slot.copy_(layer[name])
        layer[name] = slot
    return backing


class HistoricalPages(scope.Pages):
    def __init__(self, *args, git, **kwargs):
        super().__init__(*args, **kwargs)
        self.git = git
        self.backing = [views(git, layer) for layer in self.layers]
        self.slots = torch.arange(self.length, dtype=torch.int64, device="cuda")

    def update(self, i, arm, k, v):
        self.git.write(dict(**self.args, **self.layers[i]), k, v, arm, self.slots[-k.shape[0]:])

    def invoke(self, ops, idx, arm, q, k, v, store):
        if store and arm in ("old", "new"):
            x = dict(**self.args, **self.layers[idx], query=q, key=k, value=v)
            return self.git.combined(x, self.backing[idx], self.slots[-self.chunk:], arm)
        return super().invoke(ops, idx, arm, q, k, v, store)
