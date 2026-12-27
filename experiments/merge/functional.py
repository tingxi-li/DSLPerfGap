"""Re-time original test configurations at the original operator boundaries."""
import argparse
from functools import partial
import gc
from pathlib import Path

import torch

from experiments.pilot.common import session, telemetry
from .build import CACHE, HERE, RESULTS
from .functional_design import FILES, NAMES, grid
from .gems_loader import Revision
from .reductions import captures, graph_times
from .snapshots import git, history

CODE = ("functional.py", "functional_design.py", "FUNCTIONAL.md", "functional_jobs.csv",
        "history.csv", "snapshots.py", "gems_loader.py", "reductions.py", "locked.sh")


def tensor(pr, row, device="cuda"):
    shape = tuple(map(int, row["shape"].split("x")))
    dtype = getattr(torch, row["dtype"])
    if pr == 952:
        return torch.randn(shape, dtype=dtype, device=device)
    kind = row["pattern"]
    if kind == "normal":
        return torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(device)
    return torch.full(shape, int(kind == "allTrue"), device=device, dtype=dtype)


def invoke(pr, row, x, versions):
    name = row["entry"]
    dims = dict(dim=row["dim"], keepdim=row["keepdim"]) if pr == 952 or row["dim"] is not None else {}
    funcs = {a: (v, partial(getattr(v.mod, name), x, **dims)) for a, v in versions.items()}
    ref = getattr(torch, NAMES[pr])(x, **dims)
    return funcs, ref


def check_blobs(pr):
    sha = history()[pr]["after"]
    for path, expected in FILES[pr].items():
        assert git("rev-parse", sha+":"+path) == expected


@torch.inference_mode()
def execute(args):
    pr = args.pr
    meta = history()[pr]
    check_blobs(pr)
    path = args.out/f"{pr}-{args.run}.jsonl.gz"
    with session(path, 31609360+pr+args.run*50000, [str(HERE/p) for p in CODE]) as run:
        versions = {arm: Revision(meta, side, CACHE/"fg"/meta[side])
                    for arm, side in (("old", "before"), ("new", "after"))}
        run.tags = dict(pr=pr, run=args.run)
        run.write("config", meta=meta, tests=FILES[pr], smoke=args.smoke)
        rows = grid(pr)
        if args.smoke:
            rows = [rows[0], rows[-1]] + [
                next(x for x in rows if x["dim"] == 0 and x["shape"].startswith(pfx)
                     and x["dtype"] == "bfloat16" and not x["keepdim"] and x["pattern"] == pat)
                for pfx in ("200x", "4096x")
                for pat in (["normal"] if pr == 952 else ["normal", "allTrue"])]
        for case in run.order(rows):
            run.tags.update(case)
            x = tensor(pr, case)
            funcs, ref = invoke(pr, case, x, versions)
            graphs = captures(run, funcs, "functional")
            graph_times(run, graphs, ref, "functional")
            del graphs, funcs, x, ref
            print("done", run.tags, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pr", type=int, choices=NAMES, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS/"functional")
    p.add_argument("--smoke", action="store_true")
    execute(p.parse_args())
