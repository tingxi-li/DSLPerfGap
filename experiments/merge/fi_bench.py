"""Six historical FlashInfer dispatch comparisons with native entry points."""
import argparse
from contextlib import nullcontext
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
import subprocess
import sys
import time

from experiments.pilot.assets import digest
from .build import RESULTS, HERE
from .cohort import completed
from .fg_bench import SIDES, measure, trace
from .fi_build import records, path_for, load, OPS
from .fi_design import generate

FILES = ("fi_bench.py", "fi_design.py", "fi_build.py", "dispatch.csv", "dispatch_inputs.csv",
         "DISPATCH.md", "HISTORY.md", "COHORT.md", "fg_bench.py", "fg_ops.py", "design.py",
         "cohort.py", "build.py", "locked.sh")


def make(pr, params, fn, side):
    import torch
    from .fg_ops import buf, normal, ids, write_op, TYPES, H, B, F, I

    a = SimpleNamespace(**params)
    if pr in (4733, 5614):
        dt = TYPES[a.dtype]
        x = normal(a.t, 2*a.w, dtype=dt)
        out = buf(a.t, a.w, dtype=dt)

        def gold():
            return (torch.nn.functional.silu(x[:, :a.w].float())*x[:, a.w:].float()).to(dt)
        return write_op(fn, out, out, x, False), gold
    if pr in (974, 1483):
        x = (normal(a.b, a.v)*a.std).softmax(-1)
        out = buf(a.b, a.v)

        def gold():
            if a.p == 1.:
                return x/x.sum(-1, keepdim=True)
            sorted_x, order = x.sort(-1, descending=True)
            index = (sorted_x.cumsum(-1) < a.p).sum(-1, keepdim=True).clamp_max(a.v-1)
            picked = x * (x >= sorted_x.gather(1, index))
            return picked/picked.sum(-1, keepdim=True)
        return write_op(fn, out, x, out, None, a.p), gold
    if pr == 8935:
        x = normal(a.t, a.w+a.pad, dtype=B)[:, :a.w]
        w, b = normal(a.w), normal(a.w)
        out = buf(a.t, a.w, dtype=B)
        def gold():
            return torch.nn.functional.layer_norm(x.float(), (a.w,), w, b, 1e-5).to(B)
        return write_op(fn, out, out, x, w, b, 1e-5), gold
    assert pr == 6794
    q, k = normal(a.t, a.q, 128, dtype=H), normal(a.t, a.k, 128, dtype=H)
    pos = ids(a.t, I) % 1024
    out = tuple(buf(*x.shape, dtype=H) for x in (q, k))

    def gold():
        angle = pos[:, None, None].float() * (10000.**(-ids(64).float()/64.))
        c, s = angle.cos(), angle.sin()
        def rotate(x):
            y = x.float()
            left, right = (y[..., ::2], y[..., 1::2]) if a.inter else y.chunk(2, dim=-1)
            z = left*c-right*s, left*s+right*c
            v = torch.stack(z, -1).flatten(-2) if a.inter else torch.cat(z, -1)
            return v.half()
        return rotate(q), rotate(k)
    return write_op(fn, out, q, k, *out, pos, 128, bool(a.inter), 1., 10000.), gold


def worker(pr, r, dest, probe=False, schedule=None, extra_seed=0, batch="dispatch", files=FILES):
    import torch
    from experiments.pilot.common import session, sync_time, telemetry
    seed = 1_830_000_000 + r*50_000_000 + pr*5000 + extra_seed
    dev, *held = generate(pr)
    random.Random(828+pr+100_000*r).shuffle(held)
    selected = schedule or [dev]+held
    row = records()[pr]
    with session(dest, seed, [str(HERE / f) for f in files]) as run, torch.cuda.stream(
            torch.cuda.default_stream()):
        target = [int(os.environ[k]) for k in ("SM_MHZ", "MEM_MHZ")]
        run.tags = dict(id=pr, run=r, batch="check_dispatch" if probe else batch)
        run.write("task", metadata=row, clocks=target, ffi=importlib.metadata.version("apache-tvm-ffi"),
                  schedule=[d["index"] for d in selected])
        sources, binaries = {}, {}
        for key in run.order(SIDES):
            rev = SIDES[key]
            so = Path((path_for(pr, rev)/"so.txt").read_text().strip())
            binaries[key] = digest(so)
            sources[key] = SimpleNamespace(mod=load(pr, rev), selected=nullcontext)
        run.write("loaded", binaries=binaries, hw=telemetry())
        torch.cuda.reset_peak_memory_stats()
        for d in selected:
            idx = d["index"]
            run.tags.update(index=idx, workload=d["name"])
            t0 = sync_time()
            try:
                ok, err = measure(run, pr, json.loads(d["params"]), seed + 100*idx,
                                  sources, probe, adapter=make)
            except Exception:
                problem = trace()
                ok, err = False, problem.splitlines()[-1][:150]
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
    folder = args.out or RESULTS / ("check_dispatch" if args.probe else "dispatch")
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    for r in ([0] if args.probe else args.run):
        ids = sorted(args.only or OPS)
        random.Random(5678+r).shuffle(ids)
        for pr in ids:
            dest = folder / f"{pr}-{r}.jsonl.gz"
            if completed(dest):
                continue
            start = time.perf_counter()
            cmd = [sys.executable, "-u", "-m", "experiments.merge.fi_bench", "--worker",
                   str(pr), "--run", str(r), "--out", str(dest)]
            if args.probe:
                cmd += ["--probe"]
            ret = subprocess.run(cmd)
            print("status", pr, r, ret.returncode, round(time.perf_counter()-start, 2), flush=True)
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
