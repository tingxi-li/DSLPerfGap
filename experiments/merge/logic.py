"""Break, mask, and layout controls on actual short-circuit kernels."""
import argparse
import gc
import hashlib
import math
from pathlib import Path

import torch

from experiments.pilot.common import load_py, session, telemetry
from .build import CACHE, HERE, RESULTS
from .gems_loader import Revision
from .snapshots import history

PATTERNS = ("zero", "dense", "first", "middle", "last", "random", "packed", "dispersed")
WIDTHS = (4096, 8192, 8193, 16384)
INNER = (1, 32, 128, 256)
COLUMNS = 2048
FILES = ("logic.py", "gems_loader.py", "snapshots.py", "history.csv", "DISTRIBUTION.md", "locked.sh")


def inputs(n, inner, pattern, seed, device="cuda"):
    outer = COLUMNS//inner
    data = torch.zeros(outer, n, inner, device=device, dtype=torch.float16)
    t = torch.arange(COLUMNS, dtype=torch.long)
    hits = t*0
    if pattern == "zero":
        hits.fill_(n)  # unresolved sentinel
    elif pattern == "dense":
        data.fill_(1)
    elif pattern == "last":
        hits.fill_(n-1)
    elif pattern == "middle":
        hits.fill_(n//2)
    elif pattern == "random":
        hits = torch.randint(n, (COLUMNS,), generator=torch.Generator().manual_seed(seed))
    elif pattern == "packed":
        hits[-COLUMNS//8:] = n-1
    elif pattern == "dispersed":
        hits[7::8] = n-1
    else:
        assert pattern == "first"
    if pattern not in ("zero", "dense"):
        data[t//inner, hits, t % inner] = 1
    row = inner == 1 and n <= 8192
    bi = min(128, inner)
    br = min(2**(n-1).bit_length(), max(16, 2048//bi))
    trips = hits.clamp_max(n-1).view(-1, bi).amax(1)//br+1
    info = dict(hits=0 if pattern == "zero" else COLUMNS*n if pattern == "dense" else COLUMNS,
                late=int((hits == n-1).sum()), position_mean=float(hits.float().mean()),
                row=row, bi=bi if not row else None, br=br if not row else None,
                any_tiles=len(trips) if not row else None,
                any_steps=int(trips.sum()) if not row else None,
                any_full_steps=math.ceil(n/br)*len(trips) if not row else None)
    return data, info


def changed(src, key):
    before = "while start < N and tl.min((resolved | (column >= INNER)).to(tl.int32), 0) == 0:"
    assert src.count(before) == 1
    text = src.replace(before, "while start < N:")
    if key == "unmasked":
        clause = " & ~resolved[None, :]"
        assert text.count(clause) == 1
        text = text.replace(clause, "")
    return text


def operators(pr):
    row = history()[pr]
    hashes, funcs = {}, {}
    name = "any_dim" if pr == 12859 else "all_dim"
    for key, side in [("old", "before"), ("new", "after")]:
        rev = Revision(row, side, CACHE/"fg"/row[side])
        code = Path(rev.mod.__file__).read_text()
        funcs[key] = (rev, getattr(rev.mod, name))
        hashes[key] = hashlib.sha256(code.encode()).hexdigest()
        if pr == 12859 and key == "new":
            dest = CACHE/"logic"
            dest.mkdir(parents=True, exist_ok=True)
            with rev.selected():
                for variant in ("nobreak", "unmasked"):
                    text = changed(code, variant)
                    hashes[variant] = hashlib.sha256(text.encode()).hexdigest()
                    path = dest/(variant+".py")
                    path.write_text(text)
                    funcs[variant] = (rev, load_py("logic_"+variant, path).any_dim)
    return row, funcs, hashes


def measure(run, ops, pr, n, inner, seed):
    slot, _ = inputs(n, inner, "random", seed)
    # Use the same first warm input for both placement extremes. Compilation
    # and any tuning precede all of the distribution measurements.
    def call(a):
        rev, fn = ops["old" if a == "aa" else a]
        with rev.selected():
            return fn(slot, 1)
    graphs = run.capture({k: lambda k=k: call(k) for k in [*ops, "aa"]}, "reduce")
    for pattern in run.order(PATTERNS):
        x, info = inputs(n, inner, pattern, seed)
        if pr == 12858:
            x = 1-x
        slot.copy_(x)
        ref = torch.any(x, 1) if pr == 12859 else torch.all(x, 1)
        run.tags.update(pattern=pattern)
        run.write("placement", **info)
        for k, (fn, out) in graphs.items():
            fn()
            run.write("check", phase="reduce", arm=k,
                      passed=torch.equal(out, ref) and ref.dtype == out.dtype)
        for prep in run.order(("evict", "repeat")):
            run.bench({k: g[0] for k, g in graphs.items()}, "reduce", blocks=31, prep=prep)
        del run.tags["pattern"]
    print("done", run.tags, flush=True)


@torch.inference_mode()
def main(args):
    seed = 1009840+args.run*50000
    path = args.out/f"{args.pr}-{args.run}.jsonl.gz"
    with session(path, seed, [str(HERE/f) for f in FILES]) as run:
        meta, funcs, hashes = operators(args.pr)
        run.tags = dict(pr=args.pr, run=args.run)
        run.write("configuration", meta=meta, hashes=hashes, smoke=args.smoke)
        cases = [(w, inner) for w in WIDTHS for inner in INNER]
        for n, inner in run.order([(4096, 128)] if args.smoke else cases):
            run.tags.update(length=n, inner_width=inner)
            measure(run, funcs, args.pr, n, inner, seed+n)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--pr", type=int, choices=(12859, 12858), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"logic")
    main(p.parse_args())
