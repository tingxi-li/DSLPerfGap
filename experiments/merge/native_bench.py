"""Execute reported-grid native comparisons, each PR in its own process."""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

from experiments.pilot.assets import digest
from .build import RESULTS, HERE
from .cohort import completed
from .fg_bench import SIDES, measure, trace
from .native_build import ROOT, load_one, records
from .native_design import generate

FILES = ("native_bench.py", "native_design.py", "native_build.py", "native.csv", "native_inputs.csv",
         "NATIVE.md", "HISTORY.md", "COHORT.md", "fg_bench.py", "fg_ops.py",
         "design.py", "cohort.py", "build.py", "locked.sh")


def make(pr, params, fn, side):
    import torch
    from .fg_ops import buf, normal, write_op, I, TYPES
    a = SimpleNamespace(**params)
    n, d = a.n, a.d
    if pr == 63590:
        w = torch.randint(-2**31, 2**31, (n, d//8), device="cuda", dtype=I)
        s = torch.rand(n//a.g, d, device="cuda", dtype=torch.float16)+.001
        z = torch.randint(-2**31, 2**31, (n//a.g, d//8), device="cuda", dtype=I)

        def oracle():
            shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device="cuda", dtype=I)
            def unpack(m):
                return ((m.unsqueeze(-1) >> shifts) & 15).flatten(1).half()
            return ((unpack(w).reshape(-1, a.g, d)-unpack(z)[:, None])*s[:, None]).reshape(n, d)
        return lambda: fn(w, s, z, 0, 0, 0), oracle
    if pr == 25775:
        # A distinct, randomly located top-k in descending order with a gap
        # below it. BF16 draws alone would often produce ties.
        x = normal(n, d).clamp(-3, 1.25)
        pos = torch.rand(n, d, device="cuda").topk(a.k, dim=-1).indices
        vals = 2+torch.arange(a.k, 0, -1, device="cuda").float()/16
        x.scatter_(1, pos, vals.expand(n, -1))
        x = x.to(TYPES[a.dtype])
        y, idx = buf(n, a.k), buf(n, a.k, dtype=I)

        def oracle():
            probs, indices = x.float().softmax(-1).topk(a.k, dim=1)
            if a.renorm:
                probs /= probs.sum(-1, keepdim=True)
            return probs, indices.int()
        return write_op(fn, (y, idx), y, idx, x, bool(a.renorm), 0., None), oracle
    x = normal(n, d, dtype=TYPES[a.dtype])
    y = buf(n, d, dtype=torch.int8)
    if pr in (19233, 20331):
        scale = buf(n, 1)

        def oracle():
            peak = x.float().abs().amax(-1, keepdim=True)
            return (x.float()*(torch.full_like(peak, 127.)/peak)).round().to(torch.int8), peak/torch.full_like(peak, 127.)
        return write_op(fn, (y, scale), y, x, scale, None), oracle
    assert pr in (55330, 56478)
    scale = buf(n, d//a.g)

    def oracle():
        t = x.float().view(n, -1, a.g)
        # Scalar division in PyTorch CUDA can multiply by a rounded
        # reciprocal. Match the two FP32 divisions in the Git kernels.
        # One ULP here can cross the truncation threshold of int8_t.
        peak = t.abs().amax(-1).clamp_min(1e-10)
        scales = peak / torch.full_like(peak, 127.)
        return ((t / scales[:, :, None]).clamp(-128, 127).to(torch.int8).reshape(n, d), scales)
    return write_op(fn, (y, scale), x, y, scale, a.g, 1e-10, -128., 127., False), oracle


def worker(pr, r, dest, probe=False):
    import torch
    from experiments.pilot.common import session, sync_time, telemetry
    seed = 3_300_000_000 + r*100_000_000 + pr*1000
    design = generate(pr)
    held = [d for d in design if not d["documented"]]
    random.Random(9320+pr+100000*r).shuffle(held)
    selected = [d for d in design if d["documented"]]+held
    row = records()[pr]
    with session(dest, seed, [str(HERE/f) for f in FILES]) as run, torch.cuda.stream(
            torch.cuda.default_stream()):
        run.tags = dict(id=pr, run=r, batch="check_native" if probe else "native")
        run.write("task", metadata=row, clocks=[int(os.environ[k]) for k in ("SM_MHZ", "MEM_MHZ")],
                  schedule=[d["index"] for d in selected])
        sources, binaries = {}, {}
        for key in run.order(SIDES):
            rev = SIDES[key]
            so = Path((ROOT/f"nx_{pr}_{rev}"/"so.txt").read_text().strip())
            binaries[key] = digest(so)
            sources[key] = SimpleNamespace(mod=load_one(pr, rev), selected=nullcontext)
        run.write("loaded", binaries=binaries, hw=telemetry())
        torch.cuda.reset_peak_memory_stats()
        for d in selected:
            idx = d["index"]
            run.tags.update(index=idx, workload=d["name"])
            t0 = sync_time()
            try:
                ok, err = measure(run, pr, json.loads(d["params"]), seed+100*idx,
                                  sources, probe, adapter=make)
            except Exception:
                problem = trace()
                ok, err = False, problem.splitlines()[-1][:175]
                run.write("failed", error=problem)
            print(pr, r, idx, d["name"], "OK" if ok else "FAIL", err or "", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            run.write("cost", elapsed_s=sync_time()-t0, allocated=torch.cuda.max_memory_allocated(),
                      hw=telemetry())
            torch.cuda.reset_peak_memory_stats()


def main(args):
    if args.worker is not None:
        return worker(args.worker, args.run[0], args.out, args.probe)
    folder = args.out or RESULTS/("check_native" if args.probe else "native")
    errors = []
    for r in ([0] if args.probe else args.run):
        prs = sorted(args.only or records())
        random.Random(19981+r).shuffle(prs)
        for pr in prs:
            dest = folder/f"{pr}-{r}.jsonl.gz"
            if completed(dest):
                continue
            start = time.monotonic()
            cmd = [sys.executable, "-u", "-m", "experiments.merge.native_bench", "--worker",
                   str(pr), "--run", str(r), "--out", str(dest)]
            ret = subprocess.run(cmd+(["--probe"] if args.probe else []))
            print("status", pr, r, ret.returncode, round(time.monotonic()-start, 2), flush=True)
            if ret.returncode:
                errors.append((pr, r))
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--worker", type=int)
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--out", type=Path)
    main(p.parse_args())
