"""An FP64 check of SDPA on the actual native calls, with exact row-shift controls."""
import argparse
import math
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM

from .common import RESULTS, session
from .train_assets import FOLDER, REVISION, documents
from .training import run_model


def capture(model, ids):
    records, native = [], F.scaled_dot_product_attention

    def spy(q, k, v, **kw):
        y = native(q, k, v, **kw)
        row = dict(backend=type(y.grad_fn).__name__)
        records.append(row)
        if len(records) in (5, 6):
            assert kw["dropout_p"] == 0 and kw["scale"] == .125
            mask = kw.get("attn_mask")
            causal = torch.ones((ids.size(1),)*2, device=q.device, dtype=torch.bool).tril_()
            assert ((mask is None and kw["is_causal"]) or
                    (mask is not None and torch.equal(mask.squeeze(), causal)))
            assert all(t.is_contiguous() and t.dtype == torch.float32 for t in (q, k, v))
            row.update(tensors=(q.detach(), k.detach(), v.detach()), kwargs=kw, y=y.detach())

            def save_gradient(dy):
                row["grad"] = dy.detach().clone()
            y.register_hook(save_gradient)
        return y

    with patch.object(F, "scaled_dot_product_attention", spy):
        run_model(model, ids)
    assert len(records) == 6
    return records[4:]


def sdpa(tensors, dy, options, backend=None):
    inputs = [v.detach().requires_grad_() for v in tensors]
    if backend is None:
        y = F.scaled_dot_product_attention(*inputs, **options)
    else:
        with sdpa_kernel(backend):
            y = F.scaled_dot_product_attention(*inputs, **options)
    deriv = torch.autograd.grad(y, inputs, dy)
    return type(y.grad_fn).__name__, (y.detach(), *deriv)


def reference(tensors, dy, mask):
    q, k, v = (t.double() for t in tensors)
    s = (q @ k.transpose(-1, -2)) * .125
    s.masked_fill_(mask, float("-inf"))
    maxima = s.amax(-1, keepdim=True)
    p = s.softmax(-1)
    d = dy.double()
    y = p @ v
    dv = p.transpose(-1, -2) @ d
    ds = p * ((d @ v.transpose(-1, -2)) - (d*y).sum(-1, keepdim=True))
    dq = ds @ k * .125
    dk = ds.transpose(-1, -2) @ q * .125
    return maxima, (y, dq, dk, dv)


def inspect(run, item):
    x, dy = item["tensors"], item["grad"]
    n = x[0].size(2)
    mask = torch.ones((n, n), dtype=torch.bool, device="cuda").triu_(1)
    maxima, gold = reference(x, dy, mask)
    peak = maxima.abs().max().item()
    bias = x[0].new_zeros((*x[0].shape[:3], n)).masked_fill_(mask, float("-inf"))
    for arm in ("native", "efficient", "centered", "math"):
        if arm == "native":
            backend, actual = sdpa(x, dy, item["kwargs"])
            assert backend == item["backend"] and torch.equal(actual[0], item["y"])
        else:
            options = dict(scale=.125, dropout_p=0., is_causal=False,
                           attn_mask=bias-maxima.float() if arm == "centered" else bias)
            mode = SDPBackend.MATH if arm == "math" else SDPBackend.EFFICIENT_ATTENTION
            backend, actual = sdpa(x, dy, options, mode)
        norm = torch.linalg.vector_norm
        stats = {key: (norm(a.double()-b)/norm(b).clamp_min(1.e-30)).item()
                 for key, a, b in zip(("forward", "dq", "dk", "dv"), actual, gold, strict=True)}
        run.write("attention", arm=arm, backend=backend, max_abs_row_max=peak, **stats)


def constant(run):
    q = torch.zeros((1, 1, 64, 64), device="cuda")
    q[..., 0] = 1024
    k = q.clone()
    v, dy = torch.randn_like(q), torch.zeros_like(q)
    dy[0, 0, -1, 0] = 1
    for shift in (0, -131072):
        bias = torch.full_like(q, shift)
        kw = dict(attn_mask=bias, dropout_p=0., scale=.125, is_causal=False)
        _, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, bias, True, 0., False, scale=.125)
        for name, backend in (("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
            _, (y, _, _, dv) = sdpa((q, k, v), dy, kw, backend)
            avg = v[0, 0, :, 0].double().mean()
            proof = dict(arm=name, shift=shift, dv_sum=dv[0, 0, :, 0].double().sum().item(),
                         output_error=(y[0, 0, -1, 0].double()-avg).abs().item(),
                         efficient_lse=lse[0, 0, 63].item(),
                         exact_lse=131072 + shift + math.log(64))
            run.write("constant", **proof)
            print(proof, flush=True)


def main(args):
    records = documents()[60+args.run*6:66+args.run*6]
    files = ["ATTENTION.md", "attention_check.py", "training.py", "train_assets.py"]
    with session(args.out / f"attention{args.run}.jsonl.gz", 23715+args.run, files) as run:
        run.write("diagnostic", docs=[uid for uid, _ in records], revision=REVISION)
        constant(run)
        model = AutoModelForCausalLM.from_pretrained(FOLDER, local_files_only=True,
                torch_dtype=torch.float32, attn_implementation="sdpa").eval().cuda()
        for n in ((64, 320, 2048) if args.run == 0 else (2048, 320, 64)):
            for uid, seq in records:
                ids = torch.tensor([seq[:n]], device="cuda")
                for idx, data in enumerate(capture(model, ids), 4):
                    run.tags = dict(tokens=n, request=uid, layer=idx)
                    inspect(run, data)
            print(n, data["backend"], torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--run", type=int, required=True)
    main(parser.parse_args())
