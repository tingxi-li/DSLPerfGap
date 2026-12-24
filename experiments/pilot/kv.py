"""Separate key and value storage from changes to attention code, via views."""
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
from .common import RESULTS, compare, load_py, session, sync_time
from .decode import LAYER, PAGE, Pages, reference, tokens
from .paged import ENTRY, WHERE, TOTALS, QUERIES, operators, subset

# (kernel, new key storage, new value storage)
LAYOUTS = dict(old=("source", False, False), key=("source", True, False),
               value=("source", False, True), both=("source", True, True),
               new=("target", True, True), hybrid=("target", True, False))
CASES = [(n, q) for n in (512, 2048) for q in (1, 2, 128)]


def documents(run, smoke):
    tok = Tokenizer.from_file(str(model_path("tiny") / "tokenizer.json"))
    with ZipFile(DATA / "LongBench/data.zip") as z:
        rows = sorted(map(json.loads, z.open("data/multi_news.jsonl")), key=lambda d: d["_id"])
    data = [(row["_id"], ids.ids[:2048]) for row, ids in zip(
        rows, tok.encode_batch([r["context"] for r in rows], add_special_tokens=False), strict=True)
        if len(ids.ids) >= 2048]
    assert len(data) >= 18
    return data[16:18] if smoke else data[8*run:8*run+8]


def storage(args, name):
    """Change only the view descriptors over an existing physical page array."""
    kernel, nk, nv = LAYOUTS[name]
    out = args.copy()
    k, v = args["key_cache"], args["value_cache"]
    a, b = args["key_cache_paged"], args["value_cache_paged"]
    if kernel == "source":
        if nk:
            out["key_cache_paged"] = k.unflatten(-1, (-1, a.size(-1))).permute(0, 2, 3, 1, 4)
        if nv:
            out["value_cache_paged"] = v.permute(0, 2, 3, 1)
    elif not nv:
        out["value_cache"] = b.permute(0, 3, 1, 2)
    for key, buf in (("key_cache_paged", k if kernel == "source" and nk else a),
                     ("value_cache_paged", v if kernel == "source" and nv else b),
                     ("value_cache", b if kernel == "target" and not nv else v)):
        assert out[key].shape == args[key].shape and out[key].data_ptr() == buf.data_ptr()
    return out


def run_op(ops, name, args):
    kernel = LAYOUTS[name][0]
    y = torch.empty_like(args["query"])
    case = storage(args, name)
    case["output_"+kernel] = y
    return ops[kernel](**case)


def readouts(run, jobs, gold, request):
    graphs = run.capture(jobs, "cross")
    for fn, _ in graphs.values():
        fn()
    check_operators(run, graphs, gold, request)
    run.bench({k: g[0] for k, g in graphs.items()}, "cross", blocks=31, prep="evict")


def check_operators(run, graphs, gold, request):
    for arm, (_, y) in graphs.items():
        parent = "new" if arm in ("new", "hybrid") else "old"
        agree = torch.equal(y, graphs[parent][1])
        metrics = compare(y.float(), gold.float())
        run.write("check", phase="cross" if request is None else "op", arm=arm,
                  request=request, parent=parent, pair_exact=agree, **metrics)


def cross(run, ops, seed, smoke):
    infra = load_py("kv_infra", WHERE / "infra.py")
    for totals in run.order(TOTALS):
        torch.manual_seed(seed + TOTALS.index(totals))
        workload = infra.Workload("cross", seq_lens=list(zip(QUERIES[-1], totals, strict=True)),
                                  num_query_heads=16, num_kv_heads=2, head_size=128, block_size=PAGE,
                                  num_blocks=2048, dtype="bfloat16")
        full = infra.generate_inputs(workload)
        for h, q in run.order([(heads, qs) for heads in (8, 16) for qs in QUERIES]):
            args, gold = subset(full, q, totals, h)
            run.tags = dict(totals=totals, heads=h, lengths=q)
            jobs = {a: lambda a=a, args=args: run_op(ops, a, args) for a in LAYOUTS}
            if max(q) == 1:
                jobs["upper2"] = lambda args=args: run_op(ops, "old", dict(args, max_seqlen_q=2))
            readouts(run, jobs, gold, None)
        if smoke:
            break
    run.tags = {}
    print("mixed batches done", flush=True)


class Cache(Pages):
    def __init__(self, n, q, device="cuda"):
        # Two suffix tokens occupy the end of the last page just as one does.
        super().__init__(n, 1, device)
        assert q <= PAGE or q % PAGE == 0
        self.chunk = q
        self.args["max_seqlen_q"] = q
        self.args["cu_seqlens_q"][1] = q
        self.dense = torch.empty(22, 2, 1, 4, n, 64, device=device, dtype=torch.float16)

    def load(self, cache):
        super().load(cache)
        for layer, (k, v) in enumerate(cache):
            self.dense[layer, 0].copy_(k)
            self.dense[layer, 1].copy_(v)

    def clear_suffix(self):
        self.poison(range(22))
        self.dense[..., -self.chunk:, :].fill_(float("nan"))

    def update(self, layer, arm, k, v):
        _, nk, nv = LAYOUTS[arm]
        size = k.size(0)
        if nk == nv:
            return self.store(layer, "target" if nk else "source", k, v)
        new_k, new_v = self.views(layer, "target", size)
        old_k, old_v = self.views(layer, "source", size)
        width = min(size, PAGE)
        if nk:
            new_k.copy_(k)
            old_v.copy_(v.view(-1, width, 4, 64).permute(0, 2, 3, 1))
        else:
            old_k.copy_(k.view(-1, width, 4, 8, 8).permute(0, 2, 3, 1, 4))
            new_v.copy_(v)

    def attention(self, ops, arm, layer, q, k, v):
        args = dict(query=q, key=k, value=v, output_source=None, output_target=None,
                    **self.args, **self.layers[layer])
        return run_op(ops, arm, args)


def forward(model, ids, pos, mask, cache, ops, name):
    native = llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def attend(module, q, k, v, attention_mask, **kw):
        layer = module.layer_idx
        if name == "sdpa":
            keys, values = cache.dense[layer].unbind()
            keys[:, :, -cache.chunk:].copy_(k)
            values[:, :, -cache.chunk:].copy_(v)
            return native(module, q, keys, values, mask if cache.chunk > 1 else None, **kw)
        arm = "old" if name == "aa" else name
        query, key, value = map(tokens, (q, k, v))
        cache.update(layer, arm, key, value)
        y = cache.attention(ops, arm, layer, query, key, value)
        return y.unsqueeze(0), None

    with patch.object(llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": attend}):
        return model(input_ids=ids, use_cache=False, cache_position=pos,
                     position_ids=pos[None], attention_mask=mask, logits_to_keep=1).logits


def validate(cache, example):
    q = example["q"].size(0)
    assert q == cache.chunk == cache.args["max_seqlen_q"]
    assert cache.args["cu_seqlens_q"].tolist() == [0, q]
    assert cache.args["seqused_k"].tolist() == [cache.length]
    cache.validate(LAYER)
    for arm in LAYOUTS:
        cache.poison([LAYER])
        cache.update(LAYER, arm, example["k"], example["v"])
        args = storage(cache.layers[LAYER], arm)
        if LAYOUTS[arm][0] == "source":
            k = args["key_cache_paged"].permute(0, 3, 1, 2, 4)
            v = args["value_cache_paged"].permute(0, 3, 1, 2)
        else:
            k, v = args["key_cache"], args["value_cache"]
        for i, buf in enumerate((k, v)):
            assert torch.equal(buf.reshape(-1, 4, 64), tokens(cache.dense[LAYER, i]))
    for layout in ("source", "target"):
        cache.store(LAYER, layout, example["k"], example["v"])


def measure(run, model, docs, n, q, ops):
    run.tags = dict(length=n, chunk=q)
    pos = torch.arange(n-q, n, device="cuda")
    mask = (torch.arange(n, device="cuda")[None] <= pos[:, None])[None, None]
    ids = torch.tensor([docs[0][1][n-q:n]], device="cuda")
    cache = Cache(n, q)
    inputs, _, native = reference(model, torch.tensor([docs[0][1][:n]], device="cuda"), q)
    cache.load(native)
    del native
    sample = [inputs[k].clone() for k in ("q", "k", "v")]
    isolated = run.capture({a: lambda a=a: cache.attention(ops, a, LAYER, *sample) for a in LAYOUTS}, "op")
    full = run.capture({a: lambda a=a: forward(model, ids, pos, mask, cache, ops, a)
                        for a in (*LAYOUTS, "aa", "sdpa")}, "full")
    for uid, seq in docs:
        start = sync_time()
        data = torch.tensor([seq[:n]], device="cuda")
        ids.copy_(data[:, -q:])
        saved, ref, native = reference(model, data, q)
        cache.load(native)
        del native
        for buf, key in zip(sample, ("q", "k", "v"), strict=True):
            buf.copy_(saved[key])
        run.write("collect", request=uid, wall_s=sync_time()-start)
        validate(cache, saved)
        for replay, _ in isolated.values():
            replay()
        check_operators(run, isolated, saved["context"], uid)
        run.bench({a: g[0] for a, g in isolated.items()}, "op", request=uid, blocks=21, prep="evict")
        for replay, _ in full.values():
            cache.clear_suffix()
            replay()
        for name, (_, logits) in full.items():
            parent = "sdpa" if name == "sdpa" else "new" if name in ("new", "hybrid") else "old"
            same = torch.equal(logits, ref if parent == "sdpa" else full[parent][1])
            metrics = compare(logits, ref)
            run.write("check", phase="full", arm=name, request=uid, parent=parent, pair_exact=same,
                      top1=torch.equal(logits.argmax(-1), ref.argmax(-1)), **metrics)
        run.bench({a: g[0] for a, g in full.items()}, "full", blocks=11, request=uid)
    run.write("end_case", peak=torch.cuda.max_memory_allocated())
    print(n, q, "done", flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    docs = documents(args.run, args.smoke)
    seed = 910425+args.run*100
    files = ["kv.py", "paged.py", "decode.py", "CACHE.md"]
    with session(args.out / f"kv{args.run}.jsonl.gz", seed, files) as run:
        ops = operators()
        run.write("cache", revision=MODELS["tiny"][1], external=REV, smoke=args.smoke, entry=ENTRY,
                  docs=[doc for doc, _ in docs], corpus="multi_news", layouts=LAYOUTS)
        cross(run, ops, seed, args.smoke)
        model = AutoModelForCausalLM.from_pretrained(model_path("tiny"), attn_implementation="sdpa",
                                                     torch_dtype=torch.float16, local_files_only=True).eval().cuda()
        for n, q in (CASES[:3] if args.smoke else CASES if args.run == 0 else reversed(CASES)):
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
