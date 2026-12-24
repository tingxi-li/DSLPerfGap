"""Cross the factors varied by the development and decode attention workloads."""
import argparse
from pathlib import Path
from statistics import median

import torch

from .assets import ENTRIES, REV, digest, ensure_swe
from .common import RESULTS, load_py, compare, session
from .external import clean, harness, WORKER_REV

ENTRY = "vllm-project_vllm/16828/e0"
WHERE = ENTRIES / ENTRY
TOTALS = ((1328, 18, 463), (523, 37, 2011))
QUERIES = ((1, 1, 1), (1, 1, 2), (1, 1, 129), (1, 5, 129))


def operators():
    old = load_py("paged_old", WHERE / "source.py")
    new = load_py("paged_new", WHERE / "target.py")
    return dict(source=old.source_impl, target=new.optimized_impl)


def subset(full, qlens, totals, heads):
    args = full.copy()
    query, key, value, dense = [], [], [], []
    begin = 0
    for j, (t, n, count) in enumerate(zip(qlens, totals, QUERIES[-1], strict=True)):
        q = full["query"][begin+count-t:begin+count, :heads]
        begin += count
        idx = full["block_tables"][j].long()
        k, v = [full[kind][idx].reshape(-1, 2, 128)[:n] for kind in ("key_cache", "value_cache")]
        query.append(q)
        key.append(k[-t:])
        value.append(v[-t:])
        qs = q.float().transpose(0, 1)
        ks, vs = [y.float().transpose(0, 1).repeat_interleave(heads//2, dim=0) for y in (k, v)]
        scores = (qs @ ks.transpose(-1, -2)) * full["softmax_scale"]
        future = torch.ones(t, n, dtype=torch.bool, device=q.device).triu_(n-t+1)
        scores.masked_fill_(future, float("-inf"))
        dense.append((scores.softmax(-1) @ vs).transpose(0, 1))
    q = torch.cat(query).contiguous()
    starts = q.new_tensor((0, *qlens), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    args.update(query=q, key=torch.cat(key), value=torch.cat(value), max_seqlen_q=max(qlens),
                cu_seqlens_q=starts, output_source=torch.full_like(q, float("nan")),
                output_target=torch.full_like(q, float("nan")))
    if heads == 16 and qlens == QUERIES[-1]:
        assert all(torch.equal(full[k], args[k]) for k in ("query", "key", "value", "cu_seqlens_q"))
    return args, torch.cat(dense)


def measure(run, inputs, operators, util):
    args, gold = inputs
    jobs = {k: lambda fn=fn: fn(**args) for k, fn in operators.items()}
    graphs = run.capture(jobs, "cross")
    for fn, _ in graphs.values():
        fn()
    y, z = [graphs[k][1] for k in ("source", "target")]
    assert y.data_ptr() != z.data_ptr()
    result = util.check_correctness(y, z, tolerance_from_reference_only=False)
    run.write("check", **clean(result), source=compare(y.float(), gold), target=compare(z.float(), gold))
    for prep in run.order(["repeat", "evict"]):
        samples = run.bench({k: v[0] for k, v in graphs.items()}, "cross", blocks=31, prep=prep)
        print(tuple(run.tags.values()), prep, [round(median(t), 3) for t in samples.values()], flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    util = harness()
    infra = load_py("paged_infra", WHERE / "infra.py")
    ops = operators()
    seed = 84100+args.run*100
    files = ["paged.py", "PAGED.md", "external.py"]
    with session(args.out / f"paged{args.run}.jsonl.gz", seed, files) as run:
        run.write("pair", external=REV, harness=WORKER_REV, entry=ENTRY,
                  files={name: digest(WHERE / name) for name in ("infra.py", "source.py", "target.py")})
        for totals in run.order(TOTALS):
            # Reseed for each set of total lengths, keeping its KV allocation fixed.
            torch.manual_seed(seed + TOTALS.index(totals))
            lengths = list(zip(QUERIES[-1], totals, strict=True))
            w = infra.Workload("cross", seq_lens=lengths, num_query_heads=16, num_kv_heads=2,
                               head_size=128, block_size=32, num_blocks=2048, dtype="bfloat16")
            full = infra.generate_inputs(w)
            for heads, q in run.order([(h, q) for h in (8, 16) for q in QUERIES]):
                run.tags = dict(totals=totals, heads=heads, lengths=q)
                measure(run, subset(full, q, totals, heads), ops, util)
            del full


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--run", type=int, required=True)
    main(p.parse_args())
