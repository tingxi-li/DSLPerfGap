"""Post-hoc precision intervention. Compare a single call and actual model-wide reuse."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tokenizers import Tokenizer
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from transformers import AutoModelForCausalLM

from .assets import DATA, model_path, MODELS
from .common import RESULTS, compare, session
from .model import contexts, forward, record_inputs, silu_mul


@triton.jit
def _activation(X, Z, Y, N: tl.constexpr, MODE: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    offs = row * N + c
    a = tl.load(X + offs, mask=c < N, other=0.).to(tl.float32)
    b = tl.load(Z + offs, mask=c < N, other=0.)
    if MODE == 2:
        gated = tl.div_rn(a, 1.0 + libdevice.exp(-a))
    else:
        gated = a * tl.sigmoid(a)
    if MODE == 0:
        result = gated * b.to(tl.float32)
    else:
        result = gated.to(tl.float16) * b
    tl.store(Y + offs, result, mask=c < N)


def fused(x, z, mode):
    assert x.shape == z.shape and x.is_contiguous() and z.is_contiguous()
    y = torch.empty_like(x)
    n = x.size(-1)
    _activation[(x.numel()//n, triton.cdiv(n, 1024))](x, z, y, n, mode, 1024, num_warps=4)
    return y


def docs_for(name):
    from_model = Tokenizer.from_file(str(model_path(name) / "tokenizer.json"))
    qwen = Tokenizer.from_file(str(model_path("qwen") / "tokenizer.json"))
    with ZipFile(DATA / "LongBench/data.zip") as archive:
        docs = sorted(map(json.loads, archive.open("data/gov_report.jsonl")), key=lambda d: d["_id"])
    prompts = ["Summarize the following government report.\n\n" + d["context"] for d in docs]
    eligible = [(d["_id"], p) for d, p, q in
                zip(docs, prompts, qwen.encode_batch(prompts, add_special_tokens=False))
                if len(q.ids) >= 8192]
    records = [(k, from_model.encode(p, add_special_tokens=False).ids) for k, p in eligible[96:110]]
    assert len(records) == 14 and min(len(t) for _, t in records) >= max(MODELS[name][2])
    return records


def sweep(run, ops):
    # All finite binary16 gate values. Cover the SiLU result itself and
    # another 15 multipliers per input, without overflowing the final store.
    x = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32).short().view(torch.float16)
    x = x[x.isfinite()].view(1, -1)
    assert x.numel() == 63488
    z = torch.ones_like(x)
    for j in range(16):
        if j:
            z.uniform_(-1, 1)
        ref = silu_mul(x, z)
        for arm, fn in ops.items():
            out = fn(x, z)
            mismatch = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
            run.write("enumerate", j=j, arm=arm, mismatch=mismatch, size=x.numel(),
                      **compare(out, ref))
            if not j:
                print("SiLU", arm, mismatch, flush=True)


def all_layers(model, ids, activation):
    with ExitStack() as stack:
        for layer in model.model.layers:
            def replace(x, mlp=layer.mlp):
                return mlp.down_proj(activation(mlp.gate_proj(x), mlp.up_proj(x)))
            stack.enter_context(patch.object(layer.mlp, "forward", replace))
        return forward(model, ids)


def measure(run, model, n, docs, ops):
    ids = torch.tensor([docs[0][1][:n]], device="cuda")
    first = record_inputs(model, ids, "swiglu")
    x, z, static = first["gate"].clone(), first["up"].clone(), first["residual"].clone()
    local, _ = contexts(model, "swiglu", ops, ids, static)
    _, full = contexts(model, "swiglu", {k: ops[k] for k in ("inc", "precise")}, ids, static)
    full["all"] = lambda: all_layers(model, ids, ops["precise"])
    graphs = {
        "op": run.capture({k: lambda fn=op: fn(x, z) for k, op in ops.items()}, "op"),
        "module": run.capture(local, "module"),
        "full": run.capture(full, "full")
    }
    for uid, tokens in docs:
        ids.copy_(torch.tensor([tokens[:n]], device="cuda"))
        saved = record_inputs(model, ids, "swiglu")
        for out, key in ((x, "gate"), (z, "up"), (static, "residual")):
            out.copy_(saved[key])
        for phase, batch in graphs.items():
            ref = saved["logits" if phase == "full" else phase]
            for arm, (replay, y) in batch.items():
                replay()
                stats = compare(y, ref)
                run.write("check", phase=phase, arm=arm, request=uid, **stats,
                          same_bits=torch.equal(y.view(torch.int16), ref.view(torch.int16)))
                if arm in ("inc", "aa"):
                    assert stats["exact"]
            run.bench({k: g[0] for k, g in batch.items()}, phase, request=uid,
                      blocks={"op": 21, "module": 13, "full": 9}[phase],
                      prep="repeat" if phase == "op" else None)
    print(run.tags, flush=True)


@torch.inference_mode()
def main(args):
    ops = dict(inc=silu_mul, fused=lambda x, z: fused(x, z, 0),
               rounded=lambda x, z: fused(x, z, 1), precise=lambda x, z: fused(x, z, 2))
    with session(args.out / f"rounding{args.run}.jsonl.gz", 16827+args.run,
                 ["rounding.py", "model.py", "ROUNDING.md"]) as run:
        sweep(run, ops)
        if args.sweep:
            return
        for name in ("qwen", "tiny"):
            docs = docs_for(name)[args.run*7:args.run*7+7]
            model = AutoModelForCausalLM.from_pretrained(model_path(name), local_files_only=True,
                    torch_dtype=torch.float16, attn_implementation="sdpa").eval().cuda()
            run.tags = dict(model=name, layers=len(model.model.layers))
            run.write("checkpoint", revision=MODELS[name][1], docs=[k for k, _ in docs])
            lengths = (128, 2048, 8192) if name == "qwen" else (128, 2048)
            for n in (lengths if args.run == 0 else reversed(lengths)):
                run.tags.update(tokens=n)
                measure(run, model, n, docs, ops)
                gc.collect()
                torch.cuda.empty_cache()
            del model


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--sweep", action="store_true")
    main(cli.parse_args())
