"""Consume the two paged attention implementations in identical TinyLlama forwards."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama as llama

from .assets import DATA, MODELS, REV, ensure_swe, model_path
from .common import RESULTS, compare, session, sync_time
from .paged import ENTRY, operators
from .train_assets import documents as training_list

LAYER = 11
PAGE = 32


def documents(run, smoke):
    start = 72 + 8*run
    order = training_list()[32:34] if smoke else training_list()[start:start+8]
    tok = Tokenizer.from_file(str(model_path("tiny") / "tokenizer.json"))
    with ZipFile(DATA / "LongBench/data.zip") as archive:
        bodies = {doc["_id"]: doc["context"] for doc in map(json.loads, archive.open("data/gov_report.jsonl"))}
    rows = [(uid, tok.encode(bodies[uid], add_special_tokens=False).ids[:2048]) for uid, _ in order]
    assert len(rows) == (2 if smoke else 8) and all(len(data) == 2048 for _, data in rows)
    return rows


def tokens(t):
    return t.transpose(1, 2).squeeze(0).contiguous()


class Pages:
    def __init__(self, length, chunk, device="cuda"):
        assert length % PAGE == 0 and (chunk == 1 or chunk % PAGE == 0)
        count = length // PAGE
        self.length = length
        self.chunk = chunk
        self.args = dict(
            block_tables=torch.arange(count, device=device, dtype=torch.int32)[None],
            cu_seqlens_q=torch.tensor([0, chunk], device=device, dtype=torch.int32),
            seqused_k=torch.tensor([length], device=device, dtype=torch.int32),
            max_seqlen_q=chunk, max_seqlen_k=length, softmax_scale=64**-.5,
            k_scale=torch.ones(1, device=device), v_scale=torch.ones(1, device=device),
            sliding_window=0, soft_cap=0.)

        def buf(*shape):
            return torch.empty(shape, device=device, dtype=torch.float16)
        self.layers = [dict(key_cache=buf(count, PAGE, 4, 64), value_cache=buf(count, PAGE, 4, 64),
                            key_cache_paged=buf(count, 4, 8, PAGE, 8),
                            value_cache_paged=buf(count, 4, 64, PAGE)) for _ in range(22)]

    def views(self, layer, arm, count):
        p = self.layers[layer]
        if arm == "target":
            return (p["key_cache"].view(-1, 4, 64)[-count:],
                    p["value_cache"].view(-1, 4, 64)[-count:])
        blocks = (count + PAGE - 1) // PAGE
        width = min(count, PAGE)
        return (p["key_cache_paged"][-blocks:, :, :, -width:, :],
                p["value_cache_paged"][-blocks:, :, :, -width:])

    def store(self, layer, arm, k, v):
        size = k.size(0)
        dst_k, dst_v = self.views(layer, arm, size)
        if arm == "source":
            width = min(size, PAGE)
            k = k.view(-1, width, 4, 8, 8).permute(0, 2, 3, 1, 4)
            v = v.view(-1, width, 4, 64).permute(0, 2, 3, 1)
        dst_k.copy_(k)
        dst_v.copy_(v)

    def load(self, cache):
        assert len(cache) == 22
        for i, (k, v) in enumerate(cache):
            assert k.shape == v.shape == (1, 4, self.length, 64)
            keys, values = tokens(k), tokens(v)
            for arm in ("source", "target"):
                self.store(i, arm, keys, values)

    def validate(self, layer):
        # Reconstruct the two logical histories, including the last writes.
        k, v = self.views(layer, "source", self.length)
        x, y = self.views(layer, "target", self.length)
        assert torch.equal(k.permute(0, 3, 1, 2, 4).reshape_as(x), x)
        assert torch.equal(v.permute(0, 3, 1, 2).reshape_as(y), y)

    def poison(self, indices):
        for i in indices:
            for arm in ("source", "target"):
                k, v = self.views(i, arm, self.chunk)
                k.fill_(float("nan"))
                v.fill_(float("nan"))

    def attend(self, layer, arm, ops, q, k, v):
        out = torch.empty_like(q)
        return ops[arm](query=q, key=k, value=v, output_source=out if arm == "source" else None,
                        output_target=out if arm == "target" else None, **self.args, **self.layers[layer])


def reference(model, ids, chunk):
    cache = model.model(input_ids=ids[:, :-chunk], use_cache=True).past_key_values
    native = llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
    saved = {}

    def observe(module, q, k, v, mask, **kw):
        output = native(module, q, k, v, mask, **kw)
        if module.layer_idx == LAYER:
            saved.update(q=tokens(q), k=tokens(k[:, :, -chunk:]), v=tokens(v[:, :, -chunk:]),
                         context=output[0].squeeze(0))
        return output

    with patch.object(llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": observe}):
        ref = model(input_ids=ids[:, -chunk:], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return saved, ref.logits, ref.past_key_values


def forward(model, ids, position, mask, pages, ops, variant):
    def attend(module, q, k, v, attention_mask, **kw):
        layer = module.layer_idx
        arm = "target" if variant == "target" or (variant == "one" and layer == LAYER) else "source"
        query, key, value = map(tokens, (q, k, v))
        pages.store(layer, arm, key, value)
        y = pages.attend(layer, arm, ops, query, key, value)
        return y.unsqueeze(0), None

    with patch.object(llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": attend}):
        return model(input_ids=ids, use_cache=False, cache_position=position,
                     position_ids=position[None], attention_mask=mask, logits_to_keep=1).logits


def evaluate(run, phase, graphs, reference, uid, pages):
    for name, (fn, _) in graphs.items():
        if phase == "full":
            pages.poison(range(22))
        fn()
    for name, (_, actual) in graphs.items():
        score = compare(actual, reference)
        change = compare(actual, graphs["source"][1])
        top1 = bool(torch.equal(actual.argmax(-1), reference.argmax(-1))) if phase == "full" else None
        limit = .005 if phase == "full" else .002
        passed = score["finite"] and score["rel_l2"] <= limit
        run.write("check", request=uid, phase=phase, arm=name, top1=top1, passed=passed,
                  vs_source=change["rel_l2"], **score)


def measure(run, model, docs, n, q, ops):
    run.tags = dict(length=n, chunk=q)
    ids = torch.tensor([docs[0][1][n-q:n]], device="cuda")
    pos = torch.arange(n-q, n, device="cuda")
    mask = (torch.arange(n, device="cuda")[None] <= pos[:, None])[None, None]
    pages = Pages(n, q)
    example, _, cache = reference(model, torch.tensor([docs[0][1][:n]], device="cuda"), q)
    pages.load(cache)
    del cache
    static = tuple(example[k].clone() for k in ("q", "k", "v"))
    update = run.capture({a: lambda arm=a: pages.store(LAYER, arm, *static[1:]) for a in ops}, "write")
    op = run.capture({a: lambda arm=a: pages.attend(LAYER, arm, ops, *static) for a in ops}, "op")
    model_graphs = run.capture({a: lambda arm=a: forward(model, ids, pos, mask, pages, ops, arm)
                                for a in ("source", "aa", "one", "target")}, "full")
    for uid, seq in docs:
        start = sync_time()
        data = torch.tensor([seq[:n]], device="cuda")
        ids.copy_(data[:, -q:])
        saved, ref, cache = reference(model, data, q)
        pages.load(cache)
        del cache
        for tensor, key in zip(static, ("q", "k", "v"), strict=True):
            tensor.copy_(saved[key])
        run.write("collect", request=uid, wall_s=sync_time()-start)
        pages.poison([LAYER])
        for write, _ in update.values():
            write()
        pages.validate(LAYER)
        for expected, actual in zip(static[1:], pages.views(LAYER, "target", q), strict=True):
            assert torch.equal(expected, actual)
        evaluate(run, "op", op, saved["context"], uid, pages)
        run.bench({a: g[0] for a, g in update.items()}, "write", request=uid, blocks=21, inner=8, prep="repeat")
        for prep in run.order(["repeat", "evict"]):
            run.bench({a: g[0] for a, g in op.items()}, "op", request=uid, blocks=21, prep=prep)
        evaluate(run, "full", model_graphs, ref, uid, pages)
        run.bench({a: g[0] for a, g in model_graphs.items()}, "full", request=uid, blocks=11)
    run.write("end_case", peak=torch.cuda.max_memory_allocated())
    print(n, q, "complete", flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    docs = documents(args.run, args.smoke)
    files = ["decode.py", "paged.py", "train_assets.py", "PAGED.md"]
    with session(args.out / f"decode{args.run}.jsonl.gz", 72910 + args.run, files) as run:
        model = AutoModelForCausalLM.from_pretrained(
            model_path("tiny"), attn_implementation="sdpa", torch_dtype=torch.float16,
            local_files_only=True).eval().cuda()
        ops = operators()
        run.write("decode", revision=MODELS["tiny"][1], external=REV, smoke=args.smoke, entry=ENTRY,
                  docs=[uid for uid, _ in docs], page=PAGE, layer=LAYER)
        cases = [(n, q) for n in ((512,) if args.smoke else (512, 2048)) for q in (1, 128)]
        for n, q in (cases if args.run == 0 else reversed(cases)):
            measure(run, model, docs, n, q, ops)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
