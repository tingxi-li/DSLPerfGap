"""Resolve the actual old/new vLLM INT4 calls with the original default configs."""
import builtins
import functools
import json
import os
import sys
import types
from types import SimpleNamespace as NS

import torch
import triton
import triton.language as tl

from .int4_build import folder, library, WEIGHTS, LAYERS
from .moe_pair import Torch, safe_import, install, nothing


def construct(base, arm, ops, device):
    module = types.ModuleType(f"_int4_13321_{arm}")
    sys.modules[module.__name__] = module
    ns = vars(module)
    # Emit tensor sizes through create_weights without installing a loader.
    ns.update(
        __builtins__=dict(vars(builtins), __import__=safe_import),
        torch=Torch(ops), triton=triton, tl=tl, ops=ops, os=os,
        functools=functools, json=json, __file__=str(base/"fused_moe.py"),
        envs=NS(VLLM_FUSED_MOE_CHUNK_SIZE=32768, VLLM_ENABLE_MOE_ALIGN_BLOCK_SIZE_TRITON=False),
        current_platform=NS(get_device_name=lambda: device),
        logger=NS(warning=nothing, info=nothing),
        FusedMoeWeightScaleSupported=NS(GROUP=NS(value="group")),
        MoeWNA16Method=NS(get_weight_loader=nothing), set_weight_attrs=nothing,
    )
    install(ns, folder(arm)/WEIGHTS.parent, "moe_wna16", ["create_weights"], owner="MoeWNA16Method")
    names = ["write_zeros_to_output", "fused_moe_kernel_gptq_awq", "moe_align_block_size",
             "invoke_fused_moe_kernel", "get_config_file_name", "get_moe_configs", "get_default_config",
             "try_get_optimal_moe_config", "get_config_dtype_str", "fused_experts_impl"]
    if arm == "new":
        names.extend(["get_moe_wna16_block_config", "should_moe_wna16_use_cuda"])
    install(ns, base, "fused_moe", names)
    return ns


class Int4:
    def __init__(self, arm, device=None):
        self.arm = arm
        self.ops = library()
        self.ns = construct(folder(arm)/LAYERS, arm, self.ops, device or torch.cuda.get_device_name())

    def layer(self, row):
        with torch.device("meta"):
            result = torch.nn.Module()
            spec = NS(bit8_pack_factor=2, group_size=128, has_zp=True, linear_quant_method="awq")
            self.ns["create_weights"](NS(quant_config=spec), result, row["e"], row["h"],
                                      row["inner_width"], torch.float16, weight_loader=nothing)
        return result

    def config(self, w1, w2, m, top, group):
        dtype = self.ns["get_config_dtype_str"](torch.float16, use_int4_w4a16=True)
        return self.ns["try_get_optimal_moe_config"](w1, w2, top, dtype, m, block_shape=[0, group])

    def details(self, row, layer, group):
        m, top = row["m"], row["top"]
        config = self.config(layer.w13_qweight.shape, layer.w2_qweight.shape, m, top, group)
        active = self.arm == "new" and self.ns["should_moe_wna16_use_cuda"](m*top, group, row["e"], 4)

        def tile(n, k):
            cfg = config.copy()
            if self.arm == "new":
                cfg.update(self.ns["get_moe_wna16_block_config"](
                    config, active, m*top, k, n, n, group, top, config["BLOCK_SIZE_M"]))
            nk, nn = cfg["BLOCK_SIZE_K"], cfg["BLOCK_SIZE_N"]
            return dict(**cfg, splits=triton.cdiv(k, nk), chunks=triton.cdiv(n, nn),
                        divides=(k % nk == 0))

        return dict(group=group, cuda=active, config=config,
                    up=tile(row["inner_width"]*2, row["h"]), down=tile(row["h"], row["inner_width"]))

    def up(self, x, weights, group, scores, ids, down_dims):
        packed, scales, zeros = weights
        config = self.config(packed.shape, down_dims, ids.shape[0], ids.shape[1], group)
        align = self.ns["moe_align_block_size"](ids, config["BLOCK_SIZE_M"], packed.size(0))
        out = torch.empty((*ids.shape, packed.size(1)), dtype=x.dtype, device=x.device)

        def call():
            self.ns["invoke_fused_moe_kernel"](
                x, packed, out, None, scales, zeros, scores, ids, *align, False, ids.shape[1],
                config, tl.float16, False, False, True, [0, group])
            return out

        return call, out

    def module(self, x, up, down, group, scores, ids):
        return self.ns["fused_experts_impl"](
            x, up[0], down[0], scores, ids, inplace=False, use_int4_w4a16=True, w1_scale=up[1],
            w2_scale=down[1], w1_zp=up[2], w2_zp=down[2], block_shape=[0, group])
