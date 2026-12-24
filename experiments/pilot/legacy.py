"""Preserve the suite APIs separately from the native model call sites."""
import argparse
from pathlib import Path

import torch

from .common import RESULTS, session, suite, compare, sync_time


def measure(run, fns, exact):
    start = sync_time()
    ref = fns["torch"]()
    for name, fn in fns.items():
        y = fn()
        err = compare(y, ref)
        run.write("check", arm=name, **err)
        assert err["finite"] and (err["exact"] if exact else err["rel_l2"] <= .002)
    run.write("prepare", setup_s=sync_time()-start)
    graphs = run.capture(fns, "graph")
    for name, (replay, y) in graphs.items():
        replay()
        assert torch.equal(y, fns[name]())
    run.bench({k: g[0] for k, g in graphs.items()}, "graph", blocks=31, prep="repeat")
    run.bench({k: g[0] for k, g in graphs.items()}, "cold", blocks=31, prep="evict")
    samples = {k: [] for k in fns}
    order = [run.order(fns) for _ in range(51)]
    for block in order:
        for name in block:
            t0 = sync_time()
            fns[name]()
            samples[name].append(round((sync_time()-t0)*1e6, 6))
    run.write("time", phase="host", samples=samples, order=order)


def swiglu(run):
    op = "swiglu"
    tr = suite(op, "triton")
    pt, tile = suite(op, "pytorch"), suite(op, "tilelang")
    # Prime the suite autotuner with the largest row count at each width.
    for n in (32768, 8192):
        for m in (4096, 512):
            run.tags = dict(op=op, m=m, n=n)
            x = torch.randn((m, n), device="cuda", dtype=torch.float16)

            def fixed():
                a, b = x.chunk(2, -1)
                out = torch.empty_like(a)
                tr._swiglu_fwd_kernel.fn[(m, n//2//1024)](a, b, out, n, n, n//2, n//2,
                                                          BLOCK_N=1024, num_warps=4)
                return out

            measure(run, dict(torch=lambda: pt.swiglu(x), auto=lambda: tr.swiglu(x),
                              fixed=fixed, tile=lambda: tile.swiglu(x),
                              silu=lambda: torch.nn.functional.silu(x[:, :n//2])*x[:, n//2:]), False)
            run.write("autotune", resolved=str(tr._swiglu_fwd_kernel.best_config),
                      cache={str(k): str(v) for k, v in tr._swiglu_fwd_kernel.cache.items()})


def lookup(run, op, v, n, m):
    run.tags = dict(op=op, m=m, n=n, vocab=v)
    emb = op == "embedding"
    x = torch.randn((v, n), device="cuda", dtype=torch.float16)
    ids = torch.randint(0, v, (m,), device="cuda", dtype=torch.int32 if emb else torch.int64)
    impl = {"torch": suite(op, "pytorch"),
            "triton": suite(op, "triton", {"BLOCK_N": 32, "num_warps": 1}
                            if emb else {"BLOCK_SIZE_COL": 256}),
            "tile": suite(op, "tilelang", {"block_N": 2, "block_D": 256, "threads": 128}
                          if emb else {})}
    buffers = {k: x.new_full((m, n), float("nan")) for k in impl}
    assert len(set(t.data_ptr() for t in buffers.values())) == len(impl)
    if emb:
        fns = {k: lambda k=k: impl[k].embedding(ids, x, 0, v, buffers[k]) for k in impl}
    else:
        fns = {k: lambda k=k: impl[k].index_select(buffers[k], x, ids) for k in impl}
    fns["native"] = lambda: torch.index_select(x, 0, ids)
    measure(run, fns, True)


@torch.inference_mode()
def main(args):
    with session(args.out / f"legacy{args.run}.jsonl.gz", 70081 + args.run,
                 ["legacy.py", "../../ViperBench/embedding/tilelang_impl.py"]) as run:
        swiglu(run)
        lookup(run, "embedding", 8192, 256, 2048)
        lookup(run, "embedding", 131072, 1024, 131072)
        lookup(run, "index_select", 4096, 512, 256)
        lookup(run, "index_select", 65536, 2048, 4096)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    main(p.parse_args())
