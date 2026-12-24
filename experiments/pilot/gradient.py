"""Trace the effect of a single activation perturbation on model parameter gradients."""
import argparse
import contextlib
from pathlib import Path
import statistics
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from .assets import REV, ensure_swe
from .common import RESULTS, session
from .train_assets import FOLDER, REVISION, documents
from .training import load, run_model


def perturbations(model, embedding_op, layernorm_op):
    emb = model.gpt_neox.embed_in
    ln = model.gpt_neox.layers[3].post_attention_layernorm
    ref = ln.forward

    def new(x):
        return layernorm_op.apply(x, ln.weight, ln.bias, ln.eps)

    def route(value, derivative):
        # Forward equals value exactly, backward traverses only derivative.
        return value.detach() + (derivative-derivative.detach())

    def ulp(x):
        v = ref(x)
        return route(torch.nextafter(v.detach(), torch.full_like(v, float("inf"))), v)

    yield "repeat", contextlib.nullcontext()
    yield "embedding", patch.object(emb, "forward", lambda x: embedding_op.apply(emb.weight, x))
    yield "layer_norm", patch.object(ln, "forward", new)
    yield "forward_only", patch.object(ln, "forward", lambda x: route(new(x), ref(x)))
    yield "backward_only", patch.object(ln, "forward", lambda x: route(ref(x), new(x)))
    yield "native_ulp", patch.object(ln, "forward", ulp)


def run_trace(model, ids):
    state = {}
    handles = []

    def save(name):
        def mark(module, values, outputs):
            y = outputs[0] if isinstance(outputs, tuple) else outputs
            state[name] = y.detach().clone()

            def backward(dy):
                state["d_"+name] = dy.detach().clone()

            y.register_hook(backward)
        return mark

    for i, layer in enumerate(model.gpt_neox.layers):
        handles.append(layer.register_forward_hook(save(f"block{i}")))
        if i >= 3:
            handles.append(layer.attention.register_forward_hook(save(f"attention{i}")))
            handles.append(layer.mlp.register_forward_hook(save(f"mlp{i}")))
    block = model.gpt_neox.layers[3]
    handles.append(block.post_attention_layernorm.register_forward_hook(save("ln")))
    handles.append(model.gpt_neox.final_layer_norm.register_forward_hook(save("final")))
    try:
        loss, logits, grads = run_model(model, ids)
    finally:
        for handle in handles:
            handle.remove()
    state["logits"] = logits
    return loss, state, grads


def check(run, arm, actual, ref, names):
    loss, trace, gradients = actual
    gold_loss, gold, baseline = ref
    norm = torch.linalg.vector_norm
    assert trace.keys() == gold.keys()
    diffs = torch.stack([norm(a-b) for a, b in zip(gradients, baseline, strict=True)])
    scales = torch.stack([norm(y) for y in baseline])
    error = (norm(diffs)/norm(scales)).item()
    trace_diffs = torch.stack([norm(t-gold[k]) for k, t in trace.items()])
    trace_scales = torch.stack([norm(gold[k]) for k in trace])
    run.write("gradient", arm=arm, relative=error, loss_gap=abs(float(loss-gold_loss)),
              parameter_gap=dict(zip(names, diffs.tolist())), parameter_norm=dict(zip(names, scales.tolist())),
              trace_gap=dict(zip(trace, trace_diffs.tolist())), trace_norm=dict(zip(trace, trace_scales.tolist())),
              logits_abs=(trace["logits"]-gold["logits"]).abs().max().item())
    return error


def main(args):
    ensure_swe()
    records = documents()[60+args.run*6:66+args.run*6]
    files = ["gradient.py", "training.py", "train_assets.py", "GRADIENT.md"]
    with session(args.out / f"gradient{args.run}.jsonl.gz", 81223+args.run, files) as run:
        run.write("diagnostic", revision=REVISION, external=REV, docs=[uid for uid, _ in records])
        model = AutoModelForCausalLM.from_pretrained(FOLDER, local_files_only=True,
                torch_dtype=torch.float32, attn_implementation="sdpa").eval().cuda()
        emb = load(135)[2].LigerEmbeddingFunction
        ln = load(169)[2].LigerLayerNormFunction
        names = list(dict(model.named_parameters()))
        for attention in (("sdpa", "eager") if args.run == 0 else ("eager", "sdpa")):
            model.config._attn_implementation = attention
            for n in ((64, 320, 2048) if args.run == 0 else (2048, 320, 64)):
                errors = {}
                for uid, request in records:
                    run.tags = dict(tokens=n, attention=attention, request=uid)
                    ids = torch.tensor([request[:n]], device="cuda")
                    ref = run_trace(model, ids)
                    for arm, context in perturbations(model, emb, ln):
                        with context:
                            actual = run_trace(model, ids)
                        gap = check(run, arm, actual, ref, names)
                        errors.setdefault(arm, []).append(gap)
                        del actual
                    del ref
                print(attention, n, {k: statistics.median(v) for k, v in errors.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--run", type=int, required=True)
    main(p.parse_args())
