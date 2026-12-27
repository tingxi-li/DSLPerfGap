"""Compare complete upstream grids to the actual parent and isolate tile choices."""
import argparse
from contextlib import nullcontext
from functools import partial
import gc
import hashlib
import math
from pathlib import Path

import torch
import triton

from experiments.pilot.common import session, telemetry
from .build import CACHE, HERE, RESULTS
from .design import read
from .gems_loader import Revision
from .snapshots import history

TABLE = "public_reductions.csv"
FILES = ("reductions.py", "gems_loader.py", "snapshots.py", "fg_ops.py",
         "history.csv", "REDUCTIONS.md", TABLE, "locked.sh")
NAMES = {952: "argmax", 12858: "all", 12859: "any"}
PLACES = ("first", "last", "packed", "dispersed", "dense", "none")
SUBSET = (2, 3, 10, 11, 12, 16)
FORCE = ((1, 512), (4, 512), (16, 512), (64, 512), (128, 256))


def public(pr):
    return [r for r in read(HERE/TABLE) if int(r["pr"]) == pr]


def grid():
    base = [(m, n, k) for m in (1, 4, 16, 64)
            for n in (4095, 4096, 4097) for k in (64, 128, 256, 512)]
    return base+[(m, 4096, k) for m in (1, 16) for k in (127, 129)]


def put(slot, pr, pattern):
    if pattern == "normal":
        if slot.dtype == torch.bool:
            slot.copy_(torch.randint(0, 2, size=slot.shape, dtype=torch.bool, device="cpu"))
        else:
            slot.normal_()
        return
    assert pattern in PLACES and pr in (12858, 12859)
    empty = int(pr == 12858)
    slot.fill_(empty)
    if pattern == "none":
        return
    if pattern == "dense":
        slot.fill_(1-empty)
        return
    n = slot.size(1)
    x = slot.view(slot.size(0), n, -1)
    w = x.size(2)
    t = torch.arange(x.size(0)*w, device=slot.device)
    if pattern == "first":
        x[:, 0, :] = 1-empty
    elif pattern == "last":
        x[:, -1, :] = 1-empty
    else:
        assert t.numel() % 8 == 0
        late = t >= t.numel()*7//8 if pattern == "packed" else t % 8 == 7
        x[t//w, (n-1)*late.long(), t % w] = 1-empty


def wrappers(versions, pr, x, dim):
    name = NAMES[pr]
    args = (x,) if dim is None else (x, dim)
    fn = {"torch": (None, partial(getattr(torch, name), *args))}
    if dim is not None and pr != 952:
        name += "_dim"
    for arm, rev in versions.items():
        fn[arm] = (rev, partial(getattr(rev.mod, name), *args))
    return fn


def exact(result, ref):
    return result.dtype == ref.dtype and result.size() == ref.size() and torch.equal(result, ref)


def inside(source):
    return source.selected() if source else nullcontext()


def bench_timer(run, funcs, pr):
    warm, rep = (1000, 100) if pr == 952 else (12, 18)
    ref = funcs["torch"][1]()
    values, checks = {}, {}
    order = run.order(funcs)
    for name in order:
        source, fn = funcs[name]
        with inside(source):
            passes = exact(fn(), ref)
            estimates = triton.testing.do_bench(fn, warmup=warm, rep=rep, return_mode="median")
            checks[name] = passes and exact(fn(), ref)
            values[name] = 1000*estimates
    run.write("estimator", checks=checks, values=values, order=order, warm=warm, rep=rep,
              valid=all(checks.values()), hw=telemetry())


def captures(run, funcs, phase):
    def invoke(name):
        rev, fn = funcs[name if name != "aa" else "old"]
        with inside(rev):
            return fn()
    return run.capture({k: partial(invoke, k) for k in (*funcs, "aa")}, phase)


def graph_times(run, graphs, ref, phase):
    checks = {}
    for name, (fn, out) in graphs.items():
        fn()
        checks[name] = exact(out, ref)
        run.write("check", arm=name, passed=checks[name], phase=phase)
    for regime in run.order(("evict", "repeat")):
        run.bench({name: fn for name, (fn, _) in graphs.items()}, phase, blocks=31,
                  prep=regime, valid=all(checks.values()))


def published(run, versions, pr, row):
    shape = tuple(map(int, row["shape"].split("x")))
    dim = int(row["dim"]) if row["dim"] else None
    slot = torch.empty(shape, dtype=getattr(torch, row["dtype"]), device="cuda")
    put(slot, pr, "normal")
    refs = wrappers(versions, pr, slot, dim)
    run.tags.update(index=int(row["index"]), shape=row["shape"], dim=dim,
                    dtype=row["dtype"], pattern="normal")
    bench_timer(run, refs, pr)
    graphs = captures(run, refs, "grid")
    graph_times(run, graphs, refs["torch"][1](), "grid")
    if pr in (12858, 12859) and row["dtype"] == "float16" and int(row["index"]) in SUBSET:
        for pattern in run.order(PLACES):
            run.tags.update(pattern=pattern)
            put(slot, pr, pattern)
            graph_times(run, graphs, refs["torch"][1](), "grid")


def force_tiling(rev, slot, m, n, k):
    cfg = dict(inp=slot, M=m, N=n, K=k)
    with rev.selected():
        heuristics = rev.runtime.get_heuristic_config("argmax_non_inner")
        for name, fn in heuristics.items():
            cfg[name] = fn(cfg)
        jit = rev.mod.argmax_kernel_non_inner.jit_function
    def call(tk, tn, nw):
        y = torch.empty((m, k), dtype=torch.long, device=slot.device)
        jit[(m, triton.cdiv(k, tk))](slot, y, m, n, k, tk, tn, tn >= n, num_warps=nw)
        return y
    meta = {name: cfg[name] for name in heuristics}
    tk, tn, nw = (cfg[key] for key in ("TILE_K", "TILE_N", "num_warps"))
    funcs = {"heuristic": (rev, partial(call, tk, tn, nw))}
    counts = dict(old=triton.cdiv(m, 4)*k, new=m*triton.cdiv(k, tk))
    counts.update(heuristic=counts["new"], aa=counts["old"])
    for width, rows in FORCE:
        label = f"k{width}n{rows}"
        funcs[label] = (rev, partial(call, width, rows, 4))
        counts[label] = m*triton.cdiv(k, width)
    return funcs, counts, meta


def tiling(run, versions, m, n, k):
    from .fg_ops import unique
    slot = unique((m, n, k), 1, torch.float32)
    run.tags.update(m=m, n=n, k=k)
    funcs = wrappers(versions, 952, slot, 1)
    more, counts, meta = force_tiling(versions["new"], slot, m, n, k)
    run.write("grid", ctas=counts, meta=meta)
    funcs.update(more)
    ref = funcs["torch"][1]()
    graphs = captures(run, funcs, "noninner")
    graph_times(run, graphs, ref, "noninner")
    if m == 1:
        # Actual 2-D leading-axis invocation. Same N x K values in the other
        # layout, addressing the same K individual argmax decisions.
        for tag, x, d in [("leading", slot[0], 0), ("trailing", slot[0].T.contiguous(), 1)]:
            arm = wrappers(versions, 952, x, d)
            graphs2 = captures(run, arm, tag)
            graph_times(run, graphs2, ref[0], tag)


@torch.inference_mode()
def main(args):
    pr = args.pr
    assert not args.tile or pr == 952
    seed = 2391731+args.run*1000000+pr+int(args.tile)*50000
    name = "tile" if args.tile else str(pr)
    path = args.out/f"{name}-{args.run}.jsonl.gz"
    with session(path, seed, [str(HERE/f) for f in FILES]) as run:
        row = history()[pr]
        versions = {arm: Revision(row, side, CACHE/"fg"/row[side])
                    for arm, side in (("old", "before"), ("new", "after"))}
        hashes = {a: hashlib.sha256(Path(b.mod.__file__).read_bytes()).hexdigest()
                  for a, b in versions.items()}
        run.tags = dict(pr=pr, run=args.run)
        run.write("configuration", tile=args.tile, meta=row, hashes=hashes, smoke=args.smoke)
        if args.tile:
            data = [(1, 4097, 256), (64, 4096, 512)] if args.smoke else grid()
        else:
            data = public(pr)
            if args.smoke:
                subset = [("float16", 16), ("float32", 4), ("bfloat16", 0), ("bool", 10)]
                data = [x for x in data if (x["dtype"], int(x["index"])) in subset]
        for case in run.order(data):
            if args.tile:
                tiling(run, versions, *case)
            else:
                published(run, versions, pr, case)
            print("done", run.tags, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True, choices=(0, 1, 2))
    p.add_argument("--pr", type=int, required=True, choices=NAMES)
    p.add_argument("--tile", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"reductions")
    main(p.parse_args())
