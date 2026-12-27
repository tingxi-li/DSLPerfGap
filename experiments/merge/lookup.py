"""Lookup traces, exact frequency controls and full forward measurements."""
import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments.pilot.assets import digest, CORPUS, HASHES
from experiments.pilot.common import compare, session, telemetry
from .build import CACHE, HERE, RESULTS
from .gems_loader import Revision
from .site_assets import language_model, model_info, text_rows
from .snapshots import history

MODELS = ("tiny", "qwen")
FILES = ("lookup.py", "gems_loader.py", "history.csv", "snapshots.py", "site_assets.py",
         "models.py", "DISTRIBUTION.md", "locked.sh")
TYPES = ("real", "relabel", "shuffle", "sort", "uniform", "distinct", "hot64", "one")
LENGTHS = (128, 512, 2048)


def bijection(weight, seed):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(weight), generator=generator)
    return ids.to(weight.device), weight.index_select(0, ids.argsort().to(weight.device))


def describe(ids):
    ids = ids.flatten()
    vals, freq = torch.unique(ids, return_counts=True)
    return dict(distinct=int(len(vals)), peak_count=int(freq.max()),
                immediate=int((ids[1:] == ids[:-1]).sum()),
                sumsq=int(freq.square().sum()), spread=int(ids.max()-ids.min()))


def variants(x, relabel, seed):
    n = x.numel()
    assert n % 64 == 0
    gen = torch.Generator().manual_seed(seed)
    vocab = len(relabel)
    assert vocab >= n
    order = torch.randperm(n, generator=gen)
    cols = torch.randperm(vocab, generator=gen)[:n]
    items = dict(real=x, relabel=relabel[x], shuffle=x.flatten()[order].view_as(x),
                 sort=x.sort(-1).values, uniform=torch.randint(vocab, x.shape, generator=gen),
                 distinct=cols.reshape_as(x), hot64=cols[order%64].reshape_as(x),
                 one=torch.full_like(x, cols[0]))
    assert tuple(items) == TYPES
    return items


def functions(pr):
    row = history()[pr]
    jobs, hashes, sources = {}, {}, {}
    for arm, side in [("old", "before"), ("new", "after")]:
        rev = Revision(row, side, CACHE/"fg"/row[side])
        hashes[arm] = digest(Path(rev.mod.__file__))
        sources[arm] = rev

        def lookup(weight, ids, rev=rev):
            with rev.selected():
                if pr == 1046:
                    out = rev.mod.index_select(weight, 0, ids.view(-1))
                else:
                    out = rev.mod.index(weight, [ids.view(-1)])
            return out.view(*ids.shape, weight.shape[-1])

        jobs[arm] = lookup
    jobs["stock"] = lambda w, ids: F.embedding(ids, w)
    jobs["aa"] = jobs["old"]
    return row, hashes, jobs, sources


def measure(run, net, jobs, new, batches, n, shift, index_map, mapped_weight):
    module = net.model.embed_tokens
    weight = module.weight
    ids = batches[0][:, :n].cuda().clone()
    x = torch.empty_like(ids)
    x.copy_(ids)
    slot = weight.detach().clone()
    fast = None
    if hasattr(new.mod, "_linearized_adjacent_index_configs"):
        with new.selected():
            fast = bool(new.mod._linearized_adjacent_index_configs(weight, [ids.reshape(-1), None]))
    run.write("trace", shape=list(weight.shape), site="model.embed_tokens", new_candidates=fast)
    local = run.capture({a: lambda f=f: f(slot, x) for a, f in jobs.items()}, "lookup")

    def invoke(f):
        with patch.object(module, "forward", lambda u: f(weight, u)):
            return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    full = run.capture({a: lambda f=f: invoke(f) for a, f in jobs.items()}, "full")
    for j, batch in enumerate(batches):
        data = batch[:, :n]
        ids.copy_(data)
        native = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        expected = F.embedding(ids, weight)
        cases = variants(data, index_map, shift+j*100+n)
        run.tags.update(request=j)
        for key in run.order(cases):
            x.copy_(cases[key])
            slot.copy_(mapped_weight if key == "relabel" else weight)
            gold = F.embedding(x, slot)
            run.tags.update(pattern=key)
            run.write("pattern", **describe(cases[key]))
            if key in ("real", "relabel"):
                assert torch.equal(gold, expected)
            for a, (fn, out) in local.items():
                fn()
                run.write("check", arm=a, phase="lookup", passed=torch.equal(out, gold))
            for prep in run.order(("evict", "repeat")):
                run.bench({a: g[0] for a, g in local.items()}, "lookup", prep=prep, blocks=31)
            del run.tags["pattern"]
        for a, (fn, out) in full.items():
            fn()
            run.write("check", phase="full", arm=a, passed=torch.equal(out, native), **compare(out, native))
        run.bench({a: g[0] for a, g in full.items()}, "full", blocks=11)
        del run.tags["request"]
    run.write("complete", hw=telemetry())


@torch.inference_mode()
def main(args):
    seed = 435818+10000*args.run+MODELS.index(args.model)*1000
    with session(args.out/f"{args.pr}-{args.model}-{args.run}.jsonl.gz", seed,
                 [str(HERE/a) for a in FILES]) as run:
        run.tags = dict(model=args.model, pr=args.pr, run=args.run)
        row, hashes, jobs, sources = functions(args.pr)
        net = language_model(args.model, torch.float16).cuda()
        labels, batches = text_rows(args.model, args.run, 1 if args.smoke else 6, 1, 2048,
                                     reserve=24, stride=24)
        run.write("configuration", meta=model_info(args.model), git=row, hashes=hashes,
                  documents=labels, corpus=CORPUS, text=HASHES["data.zip"], smoke=args.smoke)
        mapping, mapped = bijection(net.model.embed_tokens.weight, seed)
        for n in run.order([128] if args.smoke else LENGTHS):
            run.tags.update(length=n)
            print(run.tags, flush=True)
            measure(run, net, jobs, sources["new"], batches, n, seed, mapping.cpu(), mapped)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--pr", choices=(1046, 4579), type=int, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS/"lookup")
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
