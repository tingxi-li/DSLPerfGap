"""Exploratory isolation of duplicate IDs, order, skew and embedding table addresses.

Use the earlier setup folds. These are operator-only measurements, independent
of the documents used in the two primary deployment tests. Long inputs combine
four requests with the same length. The gather is flattened to independent rows.
"""
import argparse
import hashlib
from pathlib import Path

from safetensors import safe_open
import torch

from .assets import ensure_swe, model_path, requests_for, MODELS
from .common import RESULTS, session
from .model import gathers


def distributions(ids, vocab):
    assert ids.shape[0] == 1 and ids.dtype == torch.int64
    flat = ids.flatten()

    def permutation(n):
        return torch.randperm(n, device=ids.device)

    rows = flat.unique()
    shuffle = permutation(len(flat))
    renamed = permutation(vocab)
    balanced = rows[permutation(len(rows))][torch.arange(len(flat), device=ids.device) % len(rows)]
    result = dict(real=flat, permuted=flat[shuffle], remap=renamed[flat],
                  balanced=balanced[shuffle], random=torch.randint_like(flat, vocab),
                  zero=torch.zeros_like(flat))
    assert torch.equal(flat.sort().values, result["permuted"].sort().values)
    assert torch.equal(rows, result["balanced"].unique())
    assert torch.equal(flat, renamed.argsort()[result["remap"]])
    return {key: x.view(1, -1) for key, x in result.items()}


def batch(run, model, weight, documents, size, length):
    m = size * length
    run.tags = dict(model=model, tokens=m, batch=size, length=length,
                    vocab=len(weight), width=weight.shape[1])
    ops = gathers(weight, m)
    ops["aa"] = ops["inc"]
    slots = torch.zeros((1, m), device=weight.device, dtype=torch.int64)
    graphs = run.capture({k: lambda fn=fn: fn(slots) for k, fn in ops.items()}, "gather")
    fns = {a: g[0] for a, g in graphs.items()}
    for j in range(0, len(documents), 4):
        chunk = documents[j:j+size]
        ids = torch.tensor([t[:length] for _, t in chunk], device=weight.device).view(1, m)
        groups = distributions(ids, len(weight))
        for name in run.order(groups):
            x = groups[name]
            slots.copy_(x)
            ref = ops["inc"](slots)
            for k, (replay, y) in graphs.items():
                replay()
                assert torch.equal(y, ref), k
            counts = x.unique(return_counts=True)[1]
            tags = dict(request=j//4, distribution=name)
            run.write("check", **tags, ids=[uid for uid, _ in chunk], exact=list(graphs),
                      sha=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                      unique=len(counts), max_freq=int(counts.max()), min_freq=int(counts.min()))
            for prep in run.order(["repeat", "evict"]):
                # Match one hot or one scrubbed invocation per event. A separate
                # batch of eight hot replays checks sub-microsecond near ties.
                run.bench(fns, prep, blocks=19, prep=prep, **tags)
            run.bench(fns, "hot8", blocks=13, prep="repeat", inner=8, **tags)
    print(run.tags, flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    fold = (0, 2)[args.run]
    with session(args.out / f"locality{args.run}.jsonl.gz", 78631+args.run,
                 ["locality.py", "model.py"]) as run:
        for model in ("qwen", "tiny"):
            docs = requests_for(model, fold)
            top = max(MODELS[model][2])
            with safe_open(model_path(model) / "model.safetensors", framework="pt", device="cpu") as f:
                weight = f.get_tensor("model.embed_tokens.weight").half().cuda()
            cases = [(1, top//4), (1, top), (4, top)]
            for size, length in (cases if args.run == 0 else reversed(cases)):
                batch(run, model, weight, docs, size, length)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    main(cli.parse_args())
