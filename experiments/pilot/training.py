"""Swap extracted autograd functions in an actual pretrained decoder, one at a time."""
import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from .assets import ENTRIES, REV, ensure_swe
from .common import RESULTS, session, load_py, sync_time
from .external import harness, clean, WORKER_REV
from .train_assets import documents, REVISION, FOLDER


def load(pr):
    directory = ENTRIES / "linkedin_Liger-Kernel" / str(pr) / "e0"
    src = load_py(f"src{pr}", directory / "source.py")
    target = load_py(f"target{pr}", directory / "target.py")
    return src.source_impl, target.optimized_impl, target


def run_model(model, ids):
    out = model(input_ids=ids, labels=ids, use_cache=False)
    gradients = torch.autograd.grad(out.loss, tuple(model.parameters()))
    return out.loss.detach(), out.logits.detach(), gradients


def capture_real(model, ids, locations):
    captured = {}

    def hook(name):
        def remember(module, args, y):
            captured[name] = args[0].detach()
            def gradient(dy):
                captured[name+"_dy"] = dy.detach()
            y.register_hook(gradient)
        return remember
    hooks = [module.register_forward_hook(hook(k)) for k, module in locations.items()]
    try:
        output = run_model(model, ids)
    finally:
        for h in hooks:
            h.remove()
    assert torch.equal(captured["emb"], ids)
    assert all(t.is_contiguous() for t in captured.values())
    return output, captured


def check_full(run, graphs, uid, ref):
    for arm, (replay, out) in graphs.items():
        replay()
        loss_gap = abs((out[0] - ref[0]).item())
        logit_l2 = (torch.linalg.vector_norm(out[1] - ref[1]) / torch.linalg.vector_norm(ref[1])).item()
        diffs = torch.stack([torch.linalg.vector_norm(a-b) for a, b in zip(out[2], ref[2], strict=True)])
        norms = torch.stack([torch.linalg.vector_norm(b) for b in ref[2]])
        joint = (torch.linalg.vector_norm(diffs)/torch.linalg.vector_norm(norms)).item()
        per_layer = (diffs / norms.clamp_min(1e-12)).max().item()
        strict = torch.stack([((a-b).abs() <= 1e-4 + 1e-4 * b.abs()).all()
                              for a, b in zip(out[2], ref[2], strict=True)]).all().item()
        logits_strict = torch.allclose(out[1], ref[1], rtol=1e-4, atol=1e-4)
        ok = loss_gap <= 1e-4 and logit_l2 <= 1e-4 and joint <= 1e-4
        run.write("check", phase="full", arm=arm, request=uid, loss=ref[0].item(), loss_gap=loss_gap,
                  logits_l2=logit_l2, gradient_l2=joint, worst_parameter_l2=per_layer,
                  gradients_strict=strict, logits_strict=logits_strict, ok=ok)
        if arm in ("inc", "aa"):
            assert ok


def isolated(run, graphs, uid, name, kind, util):
    for replay, _ in graphs.values():
        replay()
    checks = util.check_correctness(graphs["direct"][1], graphs["target"][1],
                                    tolerance_from_reference_only=False)
    run.write("check", request=uid, phase=kind, site=name, **clean(checks))
    for prep in run.order(["repeat", "evict"]):
        run.bench({k: g[0] for k, g in graphs.items()}, kind, blocks=21, prep=prep,
                  request=uid, site=name)


def measure(run, model, n, docs, util, tasks):
    run.tags = dict(tokens=n)
    ids = torch.tensor([docs[0][1][:n]], device="cuda")
    embedding = model.gpt_neox.embed_in
    norm = model.gpt_neox.layers[3].post_attention_layernorm
    assert embedding.padding_idx is None and norm.eps == 1.e-5
    locations = dict(emb=embedding, ln=norm)
    _, example = capture_real(model, ids, locations)
    del _
    slots = {k: torch.empty_like(v).copy_(v) for k, v in example.items()}
    args = dict(emb=dict(embeddings=embedding.weight.detach(), indices=slots["emb"],
                         grad_output=slots["emb_dy"]),
                ln=dict(x=slots["ln"], dy=slots["ln_dy"], weight=norm.weight.detach(),
                        bias=norm.bias.detach(), eps=norm.eps))
    run.write("layout", tensors={k: [list(v.shape), list(v.stride()), str(v.dtype)]
                                 for k, v in example.items()})
    pairs = {}
    for name, (direct, target, _) in tasks.items():
        pairs[name] = run.capture({"direct": lambda: direct(**args[name]),
                                   "target": lambda: target(**args[name])}, name)
    replacements = {
        "emb": lambda tokens: tasks["emb"][2].LigerEmbeddingFunction.apply(embedding.weight, tokens),
        "ln": lambda x: tasks["ln"][2].LigerLayerNormFunction.apply(x, norm.weight, norm.bias, norm.eps)
    }

    def full(site):
        if site in ("inc", "aa"):
            return run_model(model, ids)
        with patch.object(locations[site], "forward", replacements[site]):
            return run_model(model, ids)

    graphs = run.capture({k: lambda k=k: full(k) for k in ("inc", "aa", "emb", "ln")}, "full")
    for j, (uid, tokens) in enumerate(docs):
        ids.copy_(torch.tensor([tokens[:n]], device=ids.device))
        start = sync_time()
        ref, real = capture_real(model, ids, locations)
        run.write("collect", request=uid, wall_s=sync_time()-start)
        check_full(run, graphs, uid, ref)
        del ref
        for kind in run.order(["random", "real"]):
            for name in run.order(tasks):
                for k in (name, name+"_dy"):
                    if kind == "real":
                        assert real[k].stride() == slots[k].stride()
                        slots[k].copy_(real[k])
                    elif k == "emb":
                        slots[k].random_(0, embedding.num_embeddings)
                    else:
                        slots[k].normal_()
                isolated(run, pairs[name], uid, name, kind, util)
        run.bench({name: g[0] for name, g in graphs.items()}, "full", blocks=11, request=uid)
        if j == 0 or j == len(docs)-1:
            print(n, j, torch.cuda.max_memory_allocated(), flush=True)


def main(args):
    ensure_swe()
    util = harness()
    docs = documents()
    rows = docs[32:34] if args.smoke else docs[16*args.run:16*(args.run+1)]
    seed = 95700+args.run
    files = ["training.py", "train_assets.py", "TRAINING.md", "external.py"]
    with session(args.out / f"training{args.run}.jsonl.gz", seed, files) as run:
        model = AutoModelForCausalLM.from_pretrained(FOLDER, local_files_only=True,
                    torch_dtype=torch.float32, attn_implementation="sdpa").eval().cuda()
        tasks = dict(emb=load(135), ln=load(169))
        run.write("model", docs=[uid for uid, _ in rows], smoke=args.smoke, revision=REVISION,
                  params=sum(p.numel() for p in model.parameters()), external=REV, harness=WORKER_REV)
        shapes = (64, 320, 2048)
        for n in (shapes if args.run == 0 else reversed(shapes)):
            measure(run, model, n, rows, util, tasks)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
