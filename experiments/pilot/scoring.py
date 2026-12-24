"""Frozen scoring DAG, interleaved compiler images, disjoint document requests."""
import argparse
import csv
import gc
from pathlib import Path
from statistics import median

import torch
from transformers import AutoModelForCausalLM

from .assets import DATA, digest
from .common import compare, RESULTS, session
from .score_assets import FOLDER, REVISION, VOCAB, documents
from .version_test import Loaded


def load(run, folder):
    ops = {}
    for tag in ("old", "new"):
        rows = folder / f"scoring_{tag}.csv"
        run.write("compiler", stack=tag, sha=digest(rows))
        with rows.open() as f:
            for row in csv.DictReader(f):
                stem = DATA / "scoring" / tag / (row["case"] + "_80.cubin")
                ops[int(row["m"]), int(row["n"]), f"{tag}_{row['variant']}"] = Loaded(stem, row)
    return ops


def reducers(ops, positions, vocab):
    def reduce(x, kernel):
        assert x.shape == (1, positions, vocab) and x.dtype == torch.float32 and x.is_contiguous()
        return kernel(x, x.new_empty((1, positions)))
    return {arm: lambda x, fn=fn: reduce(x, fn) for (m, n, arm), fn in ops.items()
            if (m, n) == (positions, vocab)}


def tail_checks(run, ops):
    m, n = 128, 50304
    x = torch.randn((1, m, n), dtype=torch.float32, device="cuda")
    for name, t in (("zeros", torch.zeros_like(x)), ("negative", torch.full_like(x, -30)),
                    ("random", x), ("shift", x-30)):
        ref = torch.logsumexp(t.double(), -1)
        padded = torch.logaddexp(ref, torch.tensor([51200 - n], device="cuda").double().log())
        for key, fn in reducers(ops, m, n).items():
            observed = fn(t).double()
            run.write("boundary", arm=key, input=name, m=m, n=n,
                      error=(observed-ref).abs().max().item(),
                      zero_pad_error=(observed-padded).abs().max().item())


def selected(logits, ids):
    return logits.gather(-1, ids.unsqueeze(-1)).squeeze(-1)


def score(logits, ids, norm=None):
    chosen = selected(logits, ids)
    if norm is None:
        totals = torch.stack([torch.logsumexp(row, -1) for row in logits])
    else:
        totals = norm(logits)
    return chosen - totals


def reference(logits, ids):
    return selected(logits.log_softmax(-1), ids)


def validate(run, graphs, phase, uid, expected, full_ref):
    valid = {}
    for name, (call, out) in graphs.items():
        call()
        error = compare(out, expected, tol=1e-5)
        ok = error["finite"] and error["max_abs"] <= .0001
        if name in ("inc", "aa"):
            assert error["exact"]
        run.write("check", request=uid, phase=phase, arm=name, passed=ok,
                  log_softmax_error=(out-full_ref).abs().max().item(), **error)
        valid[name] = ok
    return valid


def measure(run, model, ops, m, requests):
    run.tags = dict(tokens=m, vocab=VOCAB)
    ids = torch.randint(0, VOCAB, (1, m+1), device="cuda")
    target = ids[:, 1:]
    logits = torch.randn((1, m, VOCAB), device="cuda", dtype=torch.float32)
    compiled = torch.compile(score, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    scorers = dict(inc=score, aa=score, native=reference, compiled=compiled)
    scorers.update({k: lambda x, y, fn=op: score(x, y, fn) for k, op in reducers(ops, m, VOCAB).items()})
    assert len(scorers) == 8

    def forward():
        return model(input_ids=ids[:, :-1], use_cache=False).logits.float().contiguous()

    heads = run.capture({k: lambda call=fn: call(logits, target) for k, fn in scorers.items()}, "head")
    valid = validate(run, heads, "dev", -1, score(logits, target), reference(logits, target))
    samples = run.bench({k: fn for k, (fn, _) in heads.items()}, "dev", blocks=31, prep="repeat")
    dev = {k: median(a/b for a, b in zip(t, samples["inc"])) for k, t in samples.items()}
    run.write("decision", ratio=dev, eligible=valid,
              admit=[k for k, v in dev.items() if valid[k] and v <= 1/1.1 and k not in ("inc", "aa")])
    print(m, dev, flush=True)

    full = run.capture({k: lambda call=fn: call(forward(), target) for k, fn in scorers.items()}, "full")
    for uid, seq in requests:
        ids.copy_(torch.tensor([seq[:m+1]], device="cuda"))
        logits.copy_(forward())
        expected = score(logits, target)
        other = reference(logits, target)
        for phase, graph in (("real", heads), ("full", full)):
            validate(run, graph, phase, uid, expected, other)
            run.bench({k: fn for k, (fn, _) in graph.items()}, phase, request=uid,
                      blocks=9, prep="repeat" if phase == "real" else None, warm=1)


@torch.inference_mode()
def main(args):
    files = ["SCORING.md", "score_assets.py", "train_assets.py", "scoring.py", "score_lower.py",
             "layout.py", "lower.py", "version_test.py", "../opt_kernels/logsumexp_opt.py"]
    with session(args.out / f"scoring{args.run}.jsonl.gz", 23341+args.run, files) as run:
        docs = documents()
        requests = docs[24:26] if args.smoke else docs[12*args.run:12*(args.run+1)]
        run.write("scorer", docs=[uid for uid, _ in requests], revision=REVISION, smoke=args.smoke)
        ops = load(run, args.build or args.out)
        tail_checks(run, ops)
        model = AutoModelForCausalLM.from_pretrained(FOLDER, local_files_only=True,
                torch_dtype=torch.float16, attn_implementation="sdpa").eval().cuda()
        assert model.config.vocab_size == VOCAB
        for m in ((128, 2048) if not args.run else (2048, 128)):
            measure(run, model, ops, m, requests)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--build", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run", type=int, choices=[0, 1], required=True)
    main(p.parse_args())
