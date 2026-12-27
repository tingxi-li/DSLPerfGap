"""Isolate original dispatcher modules without importing a serving runtime."""
import ast
from contextlib import contextmanager
import hashlib
import logging
import sys
from types import SimpleNamespace
from typing import NamedTuple

from .build import CACHE
from .gems_loader import namespace
from .lineage_design import git


class Capability(NamedTuple):
    major: int
    minor: int


class Platform:
    def __init__(self, cap, sms):
        self.cap = Capability(*cap)
        self.num_sms = sms

    def is_sm(self, major, minor):
        return self.cap == (major, minor)

    def is_device_capability_family(self, n):
        return self.cap.major == n//10

    def get_device_capability(self, *args):
        return self.cap

    def fp8_dtype(self):
        import torch
        return torch.float8_e4m3fn

    def is_cuda(self):
        return True

    def is_xpu(self):
        return False

    def is_rocm(self):
        return False


def extract(text, kind, name):
    lines = text.splitlines(keepends=True)
    node, = [v for v in ast.parse(text).body if isinstance(v, kind) and v.name == name]
    start = min(d.lineno for d in [node, *node.decorator_list])-1
    return "".join(lines[start:node.end_lineno])


def unsupported(*args, **kwargs):
    raise AssertionError("Unexpected unrelated execution path")


class Revision:
    def __init__(self, row, side, gpu=None):
        import torch
        import triton
        import triton.language as tl
        from experiments.pilot.common import load_py
        root, sha, pr = row["project"], row[side], int(row["pr"])
        if not gpu:
            gpu = (torch.cuda.get_device_capability(), torch.cuda.get_device_properties(0).multi_processor_count)
        platform = Platform(*gpu)
        self.hashes, self.prefix, self.modules = {}, root, {}
        cache = CACHE/"lineage"/sha
        cache.mkdir(parents=True, exist_ok=True)

        def supply(name, **kwargs):
            parts = name.split(".")
            for n in range(1, len(parts)+1):
                key = ".".join(parts[:n])
                if key not in sys.modules:
                    namespace(key, cache)
            mod = sys.modules[name]
            mod.__dict__.update(kwargs)
            return mod

        def from_git(path):
            contents = git(root, "show", sha+":"+path)
            self.hashes[path] = hashlib.sha256(contents.encode()).hexdigest()
            return contents

        def load(name, code):
            path = cache/(name+"_"+hashlib.sha256(code.encode()).hexdigest()[:10]+".py")
            if not path.exists():
                path.write_text(code)
            assert path.read_text() == code
            return load_py(f"history_{name}_{sha}", path)

        with self.selected():
            text = from_git(row["path"])
            if root == "vllm":
                log = logging.getLogger("attn_history")
                log.debug_once = log.debug
                supply("vllm.logger", init_logger=lambda name: log)
                supply("vllm.platforms", current_platform=platform)
                supply("vllm.triton_utils", tl=tl, triton=triton)
                supply("vllm.envs", VLLM_BATCH_INVARIANT=False)
                if "triton_attention_helpers" in text:
                    helper = load("helper", from_git("vllm/v1/attention/ops/triton_attention_helpers.py"))
                    names = {k: v for k, v in vars(helper).items() if not k.startswith("_")}
                    supply("vllm.v1.attention.ops.triton_attention_helpers", **names)
                    enum = extract(from_git("vllm/v1/kv_cache_interface.py"), ast.ClassDef, "KVQuantMode")
                    cls = load("quant_enum", "from enum import IntEnum, unique\n"+enum)
                    supply("vllm.v1.kv_cache_interface", KVQuantMode=cls.KVQuantMode)
            else:
                supply("sglang.srt.utils", is_hip=lambda: False, is_cuda=torch.cuda.is_available,
                       is_gfx95_supported=lambda: False, is_gfx1250_supported=lambda: False,
                       get_device_core_count=lambda device: platform.num_sms)
                supply("sglang.srt.managers.schedule_batch", global_server_args_dict={})
                supply("sglang.kernels.arch", current_arch=lambda: platform)
                flag = SimpleNamespace(get=lambda: False)
                supply("sglang.srt.environ", envs=SimpleNamespace(
                    SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS=flag, SGLANG_MLA_DECODE_TUNE=flag))
                for base in ("sglang.srt.layers.attention.triton_ops", "sglang.kernels.ops.attention"):
                    supply(base+".prefill_attention", context_attention_fwd=unsupported)
                if "sglang.kernels.ops.attention.score_mod" in text:
                    source = from_git("python/sglang/kernels/ops/attention/score_mod.py")
                    scores = load("score_mod", source)
                    funcs = {k: v for k, v in vars(scores).items() if not k.startswith("_")}
                    supply("sglang.kernels.ops.attention.score_mod", **funcs)
                if "import _extract_kv_strides" in text:
                    other = from_git("python/sglang/kernels/ops/attention/decode_attention.py")
                    src = extract(other, ast.FunctionDef, "_extract_kv_strides")
                    fn = load("stride_helper", src)._extract_kv_strides
                    supply("sglang.kernels.ops.attention.decode_attention", _extract_kv_strides=fn)
            self.mod = load(row["operation"], text)
            if pr == 4553 and side == "after":
                src = from_git("python/sglang/srt/layers/attention/triton_backend.py")
                body = extract(src, ast.FunctionDef, "get_num_kv_splits_triton")
                fn = load("choose_splits", "import triton\nimport triton.language as tl\n"+body)
                self.mod.schedule = fn.get_num_kv_splits_triton
            self.modules = self.subset()

    def subset(self):
        return {k: v for k, v in tuple(sys.modules.items())
                if k == self.prefix or k.startswith(self.prefix+".")}

    @contextmanager
    def selected(self):
        outer = self.subset()
        for name in outer:
            sys.modules.pop(name)
        sys.modules.update(self.modules)
        try:
            yield
        finally:
            for name in self.subset():
                sys.modules.pop(name)
            sys.modules.update(outer)
