"""Layer dose and cache-layout controls for paged attention in pretrained LMs."""
import argparse
import gc
import importlib
import math
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.assets import REV, CORPUS, HASHES, digest
from experiments.pilot.common import compare, session, sync_time, telemetry
from experiments.pilot.decode import PAGE, tokens
from experiments.pilot.kv import LAYOUTS, run_op, storage
from experiments.pilot.paged import WHERE, operators
from .build import HERE, RESULTS
from .site_assets import model_info, language_model, text_rows

MODELS = ("tiny", "q3", "smol17", "q25_3")
FILES = ("ATTENTION.md", "attention_scope.py", "site_assets.py", "models.py", "resources.csv")
CODE = [str(HERE/x) for x in FILES]+["PAGED.md", "paged.py", "kv.py", "decode.py"]
CASES = [(n, k) for n in (512, 2048) for k in (1, 2, 128)]


def plans(n):
    assert n >= 20 and n % 2 == 0
    def initial(k):
        return ["new"]*k+["old"]*(n-k)
    result = {key: [key]*n for key in LAYOUTS}
    result["aa"] = initial(0)
    result["sdpa"] = ["sdpa"]*n
    for k in (1, 2, 4, 8, n//2, math.ceil(n*.75)):
        result["first"+str(k)] = initial(k)
    for name, i in (("middle", n//2), ("last", n-1)):
        result[name] = initial(0)
        result[name][i] = "new"
    result["even"] = ["new", "old"]*(n//2)
    assert all(len(v) == n for v in result.values())
    return result


class Pages:
    """A cache in each physical layout. Only the suffix changes during a replay."""
    def __init__(self, model, length, chunk, device="cuda"):
        self.n = model.config.num_hidden_layers
        self.heads = h = model.config.num_key_value_heads
        self.d = d = model.model.layers[0].self_attn.head_dim
        assert d in (64, 128) and model.config.num_attention_heads//h in (1, 2, 4, 8)
        assert length % PAGE == 0 and (chunk <= PAGE or chunk % PAGE == 0)
        self.length = length
        self.chunk = chunk
        count = length // PAGE
        self.args = dict(
            block_tables=torch.arange(count, device=device, dtype=torch.int32)[None],
            cu_seqlens_q=torch.tensor([0, chunk], device=device, dtype=torch.int32),
            seqused_k=torch.tensor([length], device=device, dtype=torch.int32),
            max_seqlen_q=chunk, max_seqlen_k=length, softmax_scale=d**-.5,
            k_scale=torch.ones(1, device=device), v_scale=torch.ones(1, device=device),
            sliding_window=0, soft_cap=0.)

        def buf(*shape):
            return torch.empty(shape, device=device, dtype=model.dtype)
        self.layers = [dict(key_cache=buf(count, PAGE, h, d), value_cache=buf(count, PAGE, h, d),
                            key_cache_paged=buf(count, h, d//8, PAGE, 8),
                            value_cache_paged=buf(count, h, d, PAGE)) for _ in range(self.n)]
        self.dense = buf(self.n, 2, 1, h, length, d)

    def update(self, i, arm, k, v):
        layer = self.layers[i]
        _, nk, nv = LAYOUTS[arm]
        size, h, d = k.shape
        assert h == self.heads and d == self.d and size in (self.length, self.chunk)
        blocks = (size + PAGE - 1) // PAGE
        width = min(size, PAGE)
        if nk:
            layer["key_cache"].view(-1, h, d)[-size:].copy_(k)
        else:
            old_k = layer["key_cache_paged"][-blocks:, :, :, -width:, :]
            old_k.copy_(k.view(-1, width, h, d//8, 8).permute(0, 2, 3, 1, 4))
        if nv:
            layer["value_cache"].view(-1, h, d)[-size:].copy_(v)
        else:
            old_v = layer["value_cache_paged"][-blocks:, :, :, -width:]
            old_v.copy_(v.view(-1, width, h, d).permute(0, 2, 3, 1))

    def load(self, cache):
        assert len(cache) == self.n
        for i, (k, v) in enumerate(cache):
            assert k.shape == v.shape == (1, self.heads, self.length, self.d)
            self.dense[i, 0].copy_(k)
            self.dense[i, 1].copy_(v)
            for arm in ("old", "new"):
                self.update(i, arm, tokens(k), tokens(v))

    def clear_suffix(self):
        self.dense[..., -self.chunk:, :].fill_(float("nan"))
        for layer in self.layers:
            w = min(self.chunk, PAGE)
            n = (self.chunk + PAGE - 1)//PAGE
            layer["key_cache_paged"][-n:, :, :, -w:, :].fill_(float("nan"))
            layer["value_cache_paged"][-n:, :, :, -w:].fill_(float("nan"))
            for key in ("key_cache", "value_cache"):
                layer[key][-n:, -w:].fill_(float("nan"))

    def validate(self, i, example):
        for arm in LAYOUTS:
            self.update(i, arm, example["k"], example["v"])
            case = storage(self.layers[i], arm)
            if LAYOUTS[arm][0] == "source":
                k = case["key_cache_paged"].permute(0, 3, 1, 2, 4)
                v = case["value_cache_paged"].permute(0, 3, 1, 2)
            else:
                k, v = case["key_cache"], case["value_cache"]
            for j, x in enumerate((k, v)):
                assert torch.equal(x.reshape(-1, self.heads, self.d), tokens(self.dense[i, j]))

    def invoke(self, ops, idx, arm, q, k, v, store):
        if store:
            self.update(idx, arm, k, v)
        args = dict(query=q, key=k, value=v, output_source=None, output_target=None,
                    **self.args, **self.layers[idx])
        return run_op(ops, arm, args)


def attention_module(model):
    return importlib.import_module(type(model.model.layers[0].self_attn).__module__)


def reference(model, ids, chunk, take):
    history = model.model(input_ids=ids[:, :-chunk], use_cache=True).past_key_values
    mod = attention_module(model)
    native, saved = mod.ALL_ATTENTION_FUNCTIONS["sdpa"], {}

    def observe(module, q, k, v, mask, **kw):
        out = native(module, q, k, v, mask, **kw)
        if module.layer_idx in take:
            saved[module.layer_idx] = dict(q=tokens(q), k=tokens(k[:, :, -chunk:]),
                        v=tokens(v[:, :, -chunk:]), context=out[0].squeeze(0))
        return out

    with patch.object(mod, "ALL_ATTENTION_FUNCTIONS", {"sdpa": observe}):
        out = model(input_ids=ids[:, -chunk:], past_key_values=history, use_cache=True, logits_to_keep=1)
    assert set(saved) == set(take)
    return saved, out.logits, out.past_key_values


def forward(model, ids, pos, mask, cache, ops, plan):
    mod = attention_module(model)
    native = mod.ALL_ATTENTION_FUNCTIONS["sdpa"]
    visited = []

    def attend(module, q, k, v, attention_mask, **kw):
        layer = module.layer_idx
        visited.append(layer)
        assert kw.get("sliding_window") is None
        assert kw.get("scaling") == cache.args["softmax_scale"]
        arm = plan[layer]
        if arm == "sdpa":
            keys, values = cache.dense[layer].unbind()
            keys[:, :, -cache.chunk:].copy_(k)
            values[:, :, -cache.chunk:].copy_(v)
            return native(module, q, keys, values, mask if cache.chunk > 1 else None, **kw)
        y = cache.invoke(ops, layer, arm, tokens(q), tokens(k), tokens(v), True)
        return y.unsqueeze(0), None

    with patch.object(mod, "ALL_ATTENTION_FUNCTIONS", {"sdpa": attend}):
        out = model(input_ids=ids, use_cache=False, cache_position=pos,
                    position_ids=pos[None], attention_mask=mask, logits_to_keep=1).logits
    assert visited == list(range(cache.n))
    return out


def check(run, phase, request, arm, y, gold, parent, old, layer=None):
    full = phase == "full"
    limit = .005 if full else .002
    anchor = compare(y, gold)
    same = torch.equal(y, parent) if parent is not None else None
    good = anchor["finite"] and anchor["rel_l2"] <= limit and same is not False
    run.write("check", phase=phase, request=request, arm=arm, layer=layer,
              reference=anchor, parent_exact=same, pair=compare(y, old), passed=good,
              top1=torch.equal(y.argmax(-1), gold.argmax(-1)) if full else None)


def measure(run, model, ops, length, chunk, requests):
    pos = torch.arange(length-chunk, length, device="cuda")
    mask = (torch.arange(length, device="cuda")[None] <= pos[:, None])[None, None]
    cache = Pages(model, length, chunk)
    take = (0, cache.n//2, cache.n-1)
    plan = plans(cache.n)
    first = requests[0][:, :length].cuda()
    ids = first[:, -chunk:].clone()
    sample, _, native = reference(model, first, chunk, take)
    cache.load(native)
    del native
    inputs = {i: tuple(sample[i][k].clone() for k in ("q", "k", "v")) for i in take}
    run.write("trace", plan=plan, layers=cache.n, heads=model.config.num_attention_heads,
              kv_heads=cache.heads, d=cache.d, page=PAGE, scale=cache.args["softmax_scale"])
    graphs = {}
    for i in take:
        run.tags["layer"] = i
        for phase in ("op", "update"):
            graphs[i, phase] = run.capture({a: lambda a=a: cache.invoke(
                ops, i, a, *inputs[i], phase == "update") for a in ("old", "new", "hybrid")}, phase)
    del run.tags["layer"]
    full = run.capture({a: lambda a=a: forward(model, ids, pos, mask, cache, ops, plan[a])
                        for a in plan}, "full")
    for j, batch in enumerate(requests):
        t0 = sync_time()
        data = batch[:, :length].cuda()
        ids.copy_(data[:, -chunk:])
        saved, ref, history = reference(model, data, chunk, take)
        cache.load(history)
        del history
        for i in take:
            for buf, key in zip(inputs[i], ("q", "k", "v"), strict=True):
                buf.copy_(saved[i][key])
            cache.validate(i, saved[i])
        run.write("collect", request=j, seconds=sync_time()-t0)
        for key in run.order(graphs):
            i, phase = key
            group = graphs[key]
            for fn, _ in group.values():
                fn()
            for arm, (_, y) in group.items():
                check(run, phase, j, arm, y, saved[i]["context"],
                      group["new"][1] if arm == "hybrid" else None, group["old"][1], i)
            run.bench({a: g[0] for a, g in group.items()}, phase, layer=i,
                      blocks=21, prep="evict", request=j)
        for replay, _ in full.values():
            cache.clear_suffix()
            replay()
        for arm, (_, y) in full.items():
            parent = None
            if arm in ("aa", "key", "value", "both"):
                parent = full["old"][1]
            if arm == "hybrid":
                parent = full["new"][1]
            check(run, "full", j, arm, y, ref, parent, full["old"][1])
        run.bench({k: v[0] for k, v in full.items()}, "full", request=j, blocks=11)
    run.write("complete", peak=torch.cuda.max_memory_allocated(), hw=telemetry())


@torch.inference_mode()
def main(args):
    seed = 991872+args.run*200+MODELS.index(args.model)
    file = args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(file, seed, CODE) as run:
        net = language_model(args.model, torch.float16).cuda()
        ops = operators()
        labels, x = text_rows(args.model, args.run, 1 if args.smoke else 6, 1, 2048,
                              reserve=32, stride=8)
        run.tags = dict(pr=16828, model=args.model, run=args.run)
        run.write("configuration", metadata=model_info(args.model), corpus=CORPUS,
                  documents=labels, sha=HASHES["data.zip"], smoke=args.smoke,
                  upstream=REV, files={p.name: digest(p) for p in WHERE.glob("*.py")})
        for n, q in run.order([(512, 1), (512, 128)] if args.smoke else CASES):
            run.tags.update(length=n, chunk=q)
            print(run.tags, flush=True)
            torch.cuda.reset_peak_memory_stats()
            measure(run, net, ops, n, q, x)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"attention_scope")
    main(p.parse_args())
