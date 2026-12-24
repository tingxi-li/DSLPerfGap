"""Single-site selection and held-out inference on two pre-trained causal LMs."""
import argparse
import gc
import hashlib
from pathlib import Path
import statistics
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import triton

from .assets import ENTRIES, MODELS, REV, ensure_swe, model_path, requests_for
from .common import RESULTS, compare, load_py, session, suite, sync_time


def silu_mul(gate, up):
    return F.silu(gate) * up


def activations(m, n):
    # The models already produce separate contiguous [1, tokens, width] tensors.
    # Avoid artificial concatenation or splitting to call packed APIs.
    tr = suite("swiglu", "triton")._swiglu_fwd_kernel.fn
    tl = suite("swiglu", "tilelang")._swiglu_kernel_f16
    assert m % 16 == n % 256 == 0

    def triton_call(x, y, width):
        out = torch.empty_like(x)
        tr[(m, triton.cdiv(n, width))](x, y, out, n, n, n, n, BLOCK_N=width, num_warps=4)
        return out

    def tiled(x, y):
        out = torch.empty_like(x)
        tl(m, n, bM=16, bN=256, threads=128)(x.view(m, n), y.view(m, n), out.view(m, n))
        return out

    return {"inc": silu_mul, "tr512": lambda x, y: triton_call(x, y, 512),
            "tr1024": lambda x, y: triton_call(x, y, 1024), "tile": tiled,
            "compile": torch.compile(silu_mul, fullgraph=True, dynamic=False,
                                     options={"triton.cudagraphs": False})}


def gathers(weight, m):
    tr = suite("index_select", "triton").index_select_cat_fwd_kernel
    tl = suite("index_select", "tilelang")._index_select_kernel_f16
    liger = load_py("liger_embedding", ENTRIES / "linkedin_Liger-Kernel/135/e0/target.py")
    v, d = weight.shape
    assert m <= v and m % 4 == 0 and d % 128 == 0 and weight.is_contiguous()

    def triton_call(ids, rows, cols):
        out = weight.new_empty(1, m, d)
        tr[(triton.cdiv(m, rows), triton.cdiv(d, cols))](
            out, weight, ids, m, d, d, 1, BLOCK_SIZE_INDEX=rows, BLOCK_SIZE_COL=cols)
        return out

    def tiled(ids):
        out = weight.new_empty(m, d)
        tl(m, d, v, bN=4)(weight, ids.view(-1).int(), out)
        return out.view(1, m, d)

    return {"inc": lambda ids: F.embedding(ids, weight),
            "row1": lambda ids: triton_call(ids, 1, 256),
            "row8": lambda ids: triton_call(ids, 8, 256),
            "tile": tiled,
            # This is the external forward only, NOT the extracted training task.
            "liger": lambda ids: liger.LigerEmbeddingFunction.apply(weight, ids)}


def forward(model, ids):
    return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits


def record_inputs(model, ids, site):
    """Ground truth always comes from unmodified Hugging Face execution."""
    layers = model.model.layers
    layer = layers[len(layers)//2]
    saved = {}
    hooks = []

    def remember(module, name, before=False):
        def store(mod, args, out=None):
            saved[name] = args[0] if before else out
        hooks.append(module.register_forward_pre_hook(store) if before
                     else module.register_forward_hook(store))

    if site == "swiglu":
        remember(layer.post_attention_layernorm, "residual", True)
        remember(layer.mlp.gate_proj, "gate")
        remember(layer.mlp.up_proj, "up")
        remember(layer.mlp.down_proj, "op", True)
        remember(layer, "module")
    else:
        remember(model.model.embed_tokens, "op")
        remember(layers[0], "module")
    try:
        saved["logits"] = forward(model, ids)
    finally:
        for h in hooks:
            h.remove()
    assert all(t.is_contiguous() for t in saved.values())
    return saved


def contexts(model, site, ops, ids, static):
    """The incumbent runs the original code, including its projection order."""
    net = model.model
    layer = net.layers[len(net.layers)//2]
    mlp = layer.mlp
    embed = net.embed_tokens

    def mlp_module():
        return static + mlp(layer.post_attention_layernorm(static))

    def embed_module():
        # Preserve the model-specific mask construction. Calling layer 0
        # with an implicit causal mask changes the SDPA backend for Qwen.
        with patch.object(net, "layers", net.layers[:1]), patch.object(net, "norm", torch.nn.Identity()):
            return net(input_ids=ids, use_cache=False).last_hidden_state

    def run(op, target):
        if op is ops["inc"]:
            return target()
        if site == "swiglu":
            def replace(x):
                return mlp.down_proj(op(mlp.gate_proj(x), mlp.up_proj(x)))
            with patch.object(mlp, "forward", replace):
                return target()
        with patch.object(embed, "forward", op):
            return target()

    module = mlp_module if site == "swiglu" else embed_module
    local = {key: lambda op=op: run(op, module) for key, op in ops.items()}
    complete = {key: lambda op=op: run(op, lambda: forward(model, ids))
                for key, op in ops.items()}
    complete["aa"] = complete["inc"]
    return local, complete


def apply_inputs(slots, values):
    for dst, src in zip(slots, values, strict=True):
        assert (src.dtype, src.shape, src.stride()) == (dst.dtype, dst.shape, dst.stride())
        dst.copy_(src)


def distributions(ids, vocab):
    rand = torch.randint_like(ids, vocab)
    perm = ids[:, torch.randperm(ids.numel(), device=ids.device)]
    assert torch.equal(perm.sort().values, ids.sort().values)
    return dict(random=(rand,), permuted=(perm,), zero=(torch.zeros_like(ids),), replay=(ids,))


def validate(run, graphs, request, phase, ref, exact=False):
    valid = set()
    for arm, (replay, out) in graphs.items():
        replay()
        err = compare(out, ref)
        ok = err["finite"] and (err["exact"] if exact else
                                err["rel_l2"] <= (.005 if phase == "full" else .002))
        if phase == "full":
            err["top1"] = bool((ref.argmax(-1) == out.argmax(-1)).all())
        run.write("check", request=request, phase=phase, arm=arm, ok=ok, **err)
        if ok:
            valid.add(arm)
        if arm in ("inc", "aa"):
            assert err["exact"], (arm, phase, err)
    return valid


def timing(run, phase, graphs, uid, repeats, prep=None):
    vals = run.bench({name: g[0] for name, g in graphs.items()}, phase,
                     blocks=repeats, warm=2, prep=prep, request=uid)
    return {arm: statistics.median(times) for arm, times in vals.items()}


def measure(run, model, site, docs, m, smoke):
    net = model.model
    dev = net.embed_tokens.weight.device
    v, d = net.embed_tokens.weight.shape
    n = model.config.intermediate_size
    ids = torch.tensor([docs[0][1][:m]], dtype=torch.int64, device=dev)
    first = record_inputs(model, ids, site)
    swiglu = site == "swiglu"
    example = (first["gate"], first["up"]) if swiglu else (ids,)
    slots = tuple(torch.empty_like(t).copy_(t) for t in example)
    static = first["residual"].clone() if swiglu else None
    ops = activations(m, n) if swiglu else gathers(net.embed_tokens.weight, m)
    local, complete = contexts(model, site, ops, ids, static)
    run.write("site", layers=len(net.layers), layer=len(net.layers)//2 if swiglu else 0,
              inputs=[(list(t.shape), list(t.stride()), str(t.dtype)) for t in slots],
              vocab=v, hidden=d, intermediate=n, arms=list(ops))
    op_graph = run.capture({key: lambda op=op: op(*slots) for key, op in ops.items()}, "op")
    module_graph = run.capture(local, "module")
    full_graph = run.capture(complete, "full")
    eligible = set(ops)
    selection = {}
    count = 2 if smoke else 8
    for j, (uid, tokens) in enumerate(docs[:count]):
        ids.copy_(torch.tensor([tokens[:m]], device=dev))
        start = sync_time()
        saved = record_inputs(model, ids, site)
        run.write("collect", request=uid, wall_s=sync_time()-start)
        if swiglu:
            apply_inputs((static,), (saved["residual"],))
            real = saved["gate"], saved["up"]
            data = {"random": tuple(torch.randn_like(t) for t in real), "replay": real}
        else:
            data = distributions(ids, v)
        for phase in run.order([*data, "module"]):
            if phase == "module":
                eligible &= validate(run, module_graph, uid, phase, saved["module"], not swiglu)
                results = timing(run, phase, module_graph, uid, 15)
            else:
                inputs = data[phase]
                apply_inputs(slots, inputs)
                ref = saved["op"] if phase == "replay" else ops["inc"](*inputs)
                eligible &= validate(run, op_graph, uid, phase, ref, not swiglu)
                if not swiglu:
                    content = inputs[0].cpu()
                    run.write("ids", phase=phase, request=uid, unique=content.unique().numel(),
                              sha=hashlib.sha256(content.numpy().tobytes()).hexdigest())
                # Same timer, same graph and one invocation per event in both arms.
                for prep in run.order(["repeat", "evict"]):
                    tag = phase if prep == "repeat" else phase + "_evict"
                    stats = timing(run, tag, op_graph, uid, 21, prep=prep)
                    if prep == "repeat":
                        results = stats
                    else:
                        selection.setdefault(tag, []).append(stats)
            selection.setdefault(phase, []).append(results)
        eligible &= validate(run, full_graph, uid, "full", saved["logits"], not swiglu)
    assert "inc" in eligible
    # Persist choices *before* evaluating a test document.
    chosen = {}
    for phase, rows in selection.items():
        scores = {arm: statistics.median(row[arm] for row in rows) for arm in ops if arm in eligible}
        best = min(scores, key=scores.get)
        chosen[phase] = best
        run.write("choice", phase=phase, scores=scores, best=best,
                  admit=best if scores["inc"] >= scores[best]*1.1 else "inc")
    print("choices", chosen, "eligible", sorted(eligible), flush=True)
    for uid, tokens in docs[count:]:
        ids.copy_(torch.tensor([tokens[:m]], device=dev))
        saved = record_inputs(model, ids, site)
        apply_inputs(slots, (saved["gate"], saved["up"]) if swiglu else (ids,))
        if swiglu:
            apply_inputs((static,), (saved["residual"],))
        validate(run, op_graph, uid, "test_op", saved["op"], not swiglu)
        validate(run, module_graph, uid, "test_module", saved["module"], not swiglu)
        validate(run, full_graph, uid, "full", saved["logits"], not swiglu)
        timing(run, "test_module", module_graph, uid, 11)
        timing(run, "full", full_graph, uid, 9 if not smoke else 3)
    run.write("end_site", peak=torch.cuda.max_memory_allocated())


@torch.inference_mode()
def main(args):
    ensure_swe()
    torch._dynamo.config.recompile_limit = 32
    with session(args.out / f"{args.model}{args.run}.jsonl.gz",
                 29001 + args.run, ["model.py"]) as run:
        run.tags = dict(model=args.model, run=args.run)
        # Fold 0 was used for the timing diagnostic and fold 2 for smoke tests.
        fold = args.run if args.smoke else (3, 1)[args.run]
        docs = requests_for(args.model, fold)
        if args.smoke:
            docs = docs[:4]
        start = sync_time()
        model = AutoModelForCausalLM.from_pretrained(
            model_path(args.model), attn_implementation="sdpa", torch_dtype=torch.float16,
            local_files_only=True).eval().cuda()
        run.write("model", revision=MODELS[args.model][1], external=REV, smoke=args.smoke,
                  fold=fold, docs=[uid for uid, _ in docs], load_s=sync_time()-start)
        cases = [(m, site) for m in (args.lengths or MODELS[args.model][2])
                 for site in ("swiglu", "gather")]
        for m, site in (cases if args.run % 2 == 0 else reversed(cases)):
            run.tags.update(site=site, tokens=m)
            print(run.tags, flush=True)
            measure(run, model, site, docs, m, args.smoke)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
