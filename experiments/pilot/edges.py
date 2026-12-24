"""Check an out-of-range reduction fallback against two analytical predictions."""
import argparse
import csv
from pathlib import Path

import torch

from .assets import DATA, digest
from .common import RESULTS, session
from .version_test import Loaded


@torch.inference_mode()
def probe(run, out):
    m, n = 128, 50304
    table = out / "edges.csv"
    run.write("kernels", sha=digest(table), m=m, n=n)
    kernels = {}
    with table.open() as f:
        for row in csv.DictReader(f):
            name, v = row["case"], row["version"]
            file = DATA / "edges" / v / f"{name}_80.cubin"
            kernel = Loaded(file, row)
            assert int(row["n"]) == (51200 if name == "prepad" else n)

            def call(t, fn=kernel, prepad=name == "prepad"):
                if prepad:
                    t = torch.nn.functional.pad(t, (0, 51200-n), value=float("-inf"))
                return fn(t, t.new_empty(m))
            kernels[v + "_" + name] = call
    assert len(kernels) == 15*3
    x = torch.randn((m, n), device="cuda")
    funcs = {k: lambda f=fn: f(x) for k, fn in kernels.items()}
    funcs["library"] = lambda: x.logsumexp(-1)
    graphs = run.capture(funcs, "graph")
    normal = x.clone()
    for group, t in [("zeros", torch.zeros_like(x)), ("negative", torch.full_like(x, -30)),
                     ("random", normal), ("shift", normal-30)]:
        x.copy_(t)
        ref = torch.logsumexp(x.double(), -1)
        padded = torch.logaddexp(ref, torch.tensor([51200-n], device="cuda").double().log())
        failed = []
        for name, (replay, y) in graphs.items():
            replay()
            assert torch.equal(funcs[name](), y)
            err = (y.double()-ref).abs().max().item()
            zero = (y.double()-padded).abs().max().item()
            if err > 1e-4:
                failed.append(name)
            run.write("check", input=group, arm=name, error=err, zero_pad_error=zero,
                      passed=err <= 1e-4, matches_zero_pad=zero <= 1e-4)
        print(group, failed, flush=True)
        if group == "random":
            run.bench({k: g[0] for k, g in graphs.items()}, "graph", blocks=31, prep="repeat")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--run", type=int, required=True)
    args = p.parse_args()
    files = ["edges.py", "edge_lower.py", "SCORING.md", "build_edges.sh", "build_releases.sh",
             "layout.py", "lower.py", "releases.py", "version_test.py", "../opt_kernels/logsumexp_opt.py"]
    with session(args.out / f"edges{args.run}.jsonl.gz", 91231+args.run, files) as run:
        probe(run, args.out)
