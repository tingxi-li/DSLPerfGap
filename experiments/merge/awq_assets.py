"""Verify official checkpoint tensors, including every AWQ parameter."""
from collections import Counter
import math
import subprocess

from experiments.pilot.assets import digest
from .design import HERE, read
from .models import directory

MODELS = ("awq05", "awq15", "awq30", "awq40")


def manifest(key, fetch=False):
    files = [x for x in read(HERE/"awq_weights.csv") if x["id"] == key]
    assert len(files) == 4
    for r in files:
        path = directory(key)/r["file"]
        if fetch and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".part")
            url = "https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**r)
            subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "15",
                            url, "-o", tmp], check=True)
            assert tmp.stat().st_size == int(r["size"]) and digest(tmp) == r["sha256"]
            tmp.replace(path)
        assert path.stat().st_size == int(r["size"]) and digest(path) == r["sha256"]
    return files


def unpack(x):
    import torch
    shifts = torch.tensor((0, 16, 4, 20, 8, 24, 12, 28), dtype=torch.int32, device=x.device)
    return ((x[..., None] >> shifts) & 15).flatten(-2).half()


def reference(q, s, z):
    n = q.size(0)
    d = s.size(1)
    return ((unpack(q).view(-1, 128, d) - unpack(z)[:, None])*s[:, None]).reshape(n, d)


def load(key, device="cuda"):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_utils import no_init_weights

    files = manifest(key)
    root = directory(key)
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    spec = cfg.quantization_config
    assert spec["bits"] == 4 and spec["group_size"] == 128 and spec["zero_point"]
    assert spec["quant_method"] == "awq" and spec["version"].lower() == "gemm"
    del cfg.quantization_config
    with no_init_weights():
        net = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16,
                                              attn_implementation="sdpa")
    tensors = load_file(str(root/"model.safetensors"), device="cpu")
    assert cfg.tie_word_embeddings
    tensors.setdefault("lm_head.weight", tensors["model.embed_tokens.weight"])
    assert tensors["lm_head.weight"].equal(tensors["model.embed_tokens.weight"])
    weights = {}
    for name, m in net.named_modules():
        if name+".qweight" not in tensors:
            continue
        assert isinstance(m, torch.nn.Linear)
        q, s, z = [tensors.pop(name+"."+k).to(device) for k in ("qweight", "scales", "qzeros")]
        n, d = m.in_features, m.out_features
        assert n%128 == d%128 == 0, (name, n, d)
        assert q.dtype == z.dtype == torch.int32 and s.dtype == torch.float16
        assert q.shape == (n, d//8) and s.shape == (n//128, d) and z.shape == (n//128, d//8)
        weights[name] = (q, s, z)
        # Maintain a dense implementation for history and logits checks. Same
        # logical weight, calculated with PyTorch nibble operations.
        dense = reference(q, s, z)
        tensors[name+".weight"] = dense.T
    assert len(weights) == cfg.num_hidden_layers*7, len(weights)
    net.load_state_dict(tensors, strict=True, assign=True)
    net.tie_weights()
    net = net.to(device=device, dtype=torch.float16).eval()
    assert all(p.dtype == torch.float16 for p in net.parameters())
    return net, weights, files


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or MODELS:
        print(name, len(manifest(name, fetch=True)), "verified")
