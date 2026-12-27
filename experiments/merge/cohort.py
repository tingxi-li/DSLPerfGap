"""Execute pre-specified PR pairs on all released inputs, one PR per process."""
import argparse
from collections import defaultdict
import gc
import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from experiments.pilot.assets import digest, REV
from .build import HERE, RESULTS, ENTRIES, ensure_swe, setup
from .design import NEW, PRIOR, DYNAMIC, read

FILES = ("build.py", "cohort.py", "design.py", "COHORT.md", "merges.csv", "workloads.csv",
         "frame.csv", "locked.sh")


def matrix():
    rows = defaultdict(list)
    for row in read(HERE / "workloads.csv"):
        rows[int(row["id"])].append(row)
    return dict(rows)


def links(files=FILES):
    return [str(HERE / f) for f in files] + ["external.py"]


def load_case(idx):
    from experiments.pilot.common import load_py
    from experiments.pilot.external import harness
    import torch
    util = harness()
    entry = read(HERE / "frame.csv")[idx]["entry"]
    folder = ENTRIES / entry
    infra, direct, target = [load_py("task_" + f, folder / (f+".py"))
                             for f in ("infra", "source", "target")]
    arm = direct.source_impl
    if idx in DYNAMIC:
        torch._dynamo.config.recompile_limit = 64
        arm = torch.compile(arm, dynamic=True)
    tasks = {"old": arm, "new": target.optimized_impl}
    return util, infra, tasks, direct.source_impl if idx in DYNAMIC else None


def chunk_check(util, x, y):
    """Check every element with the published tolerances. Limit check workspace."""
    import torch

    def wrap(value):
        return value if isinstance(value, (tuple, list)) else [value]

    def check(a, b):
        return util.check_correctness(a, b, tolerance_from_reference_only=False)

    xs, ys = wrap(x), wrap(y)
    if len(xs) != len(ys) or not all(isinstance(a, torch.Tensor) and
                                     isinstance(b, torch.Tensor) and a.shape == b.shape
                                     for a, b in zip(xs, ys)):
        return check(x, y) | {"pieces": 1}
    limit = 2**25
    if all(a.numel() <= limit for a in xs):
        return check(x, y) | {"pieces": 1}
    if util._shares_memory(x, y):
        return {"passed": False, "error": "shared output storage", "pieces": 0}
    n, peak, rtol, atol = 0, 0, 0, 0
    for a, b in zip(xs, ys):
        if a.numel() <= limit:
            chunks = [(a, b)]
        else:
            axis = max(range(a.ndim), key=a.size)
            extent = max(1, limit // (a.numel() // a.size(axis)))
            chunks = zip(a.split(extent, axis), b.split(extent, axis))
        for u, v in chunks:
            c = check(u, v)
            n += 1
            if not c["passed"]:
                return dict(c, pieces=n)
            peak = max(peak, c["max_abs_error"])
            rtol, atol = max(rtol, c["rtol"]), max(atol, c["atol"])
    return dict(passed=True, pieces=n, max_abs_error=peak, rtol=rtol, atol=atol)


def measure(run, loaded, workload, seed, blocks=31, ncheck=10):
    import torch
    import numpy as np
    from experiments.pilot.common import sync_time, telemetry
    from experiments.pilot.external import clean

    util, infra, funcs, reference = loaded
    rng = random.Random(seed)
    # Prospective ORDER diagnostic. No device operations or extra sync.
    charge = run.tags.get("batch","").startswith("order-")
    elapsed = {}
    if charge:
        start_pairs = time.perf_counter()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in events:
        e.record()
    orders, checks, eager = [], [], []
    vals, warmup = {k: [] for k in funcs}, {k: 0.0 for k in funcs}
    memory = {}
    for j in range(-3, blocks):
        random.seed(seed+j)
        np.random.seed(seed+j)
        torch.manual_seed(seed+j)
        args = infra.generate_inputs(workload, device="cuda")
        validate = 0 <= j < ncheck
        out = {}
        if validate and reference:
            gold = util.invoke(reference, util.clone_args(args))
        order = ["old", "new"]
        rng.shuffle(order)
        if j >= 0:
            orders.append(order)
        for i, arm in enumerate(order):
            values = args if i else util.clone_args(args)
            if j < 0:
                ta = sync_time()
                result = util.invoke(funcs[arm], values)
                warmup[arm] += sync_time() - ta
            else:
                torch.cuda._sleep(1_000_000)
                run.scratch.fill_(j)
                events[0].record()
                result = util.invoke(funcs[arm], values)
                events[1].record()
                events[1].synchronize()
                dt = events[0].elapsed_time(events[1])*1e3
                if not math.isfinite(dt) or dt <= 0:
                    raise ValueError(f"unusable event time {dt}")
                vals[arm].append(round(dt, 6))
            if validate:
                out[arm] = result
            del values, result
        del args
        if validate:
            checks.append(clean(chunk_check(util, out["old"], out["new"])))
            if reference:
                eager.append(clean(chunk_check(util, gold, out["old"])))
                del gold
        del out
        if charge and j in (13, 30):
            elapsed["prefix"+str(j+1)] = time.perf_counter()-start_pairs
        if j in (-1, 9, blocks-1):
            memory[j] = telemetry()
    ok = all(c["passed"] for c in checks + eager)
    run.write("time", seed=seed, phase="release", samples=vals, order=orders, checks=checks,
              baseline_checks=eager, valid=ok, setup_s=warmup, snapshots=memory, hw=telemetry(), **elapsed)


def worker(idx, repeat, rows, dest, files=FILES, batch="cohort", extra_seed=0):
    setup(idx)
    import torch
    from experiments.pilot.common import session, sync_time, telemetry
    from experiments.pilot.external import WORKER_REV, message
    seed = 1_000_000_000 + 100_000_000*repeat + 100_000*idx + extra_seed
    folder = ENTRIES / read(HERE / "frame.csv")[idx]["entry"]
    with session(dest, seed, links(files)) as run, torch.cuda.stream(torch.cuda.default_stream()):
        sync_time()
        target = [int(os.environ[k]) for k in ("SM_MHZ", "MEM_MHZ")]
        expected = torch.cuda.get_device_capability()
        assert float(os.environ["TORCH_CUDA_ARCH_LIST"]) == float(f"{expected[0]}.{expected[1]}")
        run.tags = dict(id=idx, run=repeat, batch=batch)
        run.write("task", rev=REV, harness=WORKER_REV, clocks=target,
                  bld={k: os.environ.get(k) for k in ["TORCH_CUDA_ARCH_LIST", "MAX_JOBS"]},
                  upstream={p.name: digest(p) for p in folder.glob("*.py")},
                  baseline="dynamic" if idx in DYNAMIC else "direct",
                  schedule=[int(row["index"]) for row in rows])
        loaded = load_case(idx)
        run.write("loaded", hw=telemetry())
        torch.cuda.reset_peak_memory_stats()
        for row in rows:
            number = int(row["index"])
            w = loaded[1].FULL_WORKLOADS[number]
            assert w.name == row["name"]
            run.tags.update(index=number, workload=w.name)
            print(idx, repeat, number, w.name, flush=True)
            start = sync_time()
            try:
                measure(run, loaded, w, seed + 1000*number)
            except Exception as exc:
                print("FAIL", idx, number, message(exc), flush=True)
                run.write("failed", error=message(exc))
            gc.collect()
            torch.cuda.empty_cache()
            run.write("cost", elapsed_s=sync_time()-start, allocated=torch.cuda.max_memory_allocated(),
                      hw=telemetry())
            torch.cuda.reset_peak_memory_stats()


def completed(dest):
    if not dest.exists():
        return False
    with gzip.open(dest, "rt") as f:
        if json.loads(list(f)[-1])["kind"] != "done":
            raise ValueError(f"Inspect incomplete process at {dest}")
    return True


def main(ns):
    if ns.worker is not None:
        idx = ns.worker
        dev, *rest = matrix()[idx]
        random.Random(12357+idx+1000*ns.run[0]).shuffle(rest)
        return worker(idx, ns.run[0], [dev]+rest, ns.out)
    ensure_swe()
    ns.out.mkdir(parents=True, exist_ok=True)
    errors = []
    for r in ns.run:
        cases = list(ns.only or NEW+PRIOR)
        random.Random(9403+r).shuffle(cases)
        for idx in cases:
            dest = ns.out / f"{idx}-{r}.jsonl.gz"
            if completed(dest):
                continue
            start = time.perf_counter()
            ret = subprocess.run([sys.executable, "-u", "-m", "experiments.merge.cohort", "--worker",
                                  str(idx), "--run", str(r), "--out", dest])
            if ret.returncode:
                errors.append((idx, r))
            print("status", idx, r, ret.returncode, round(time.perf_counter()-start, 2), flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out", type=Path, default=RESULTS / "cohort")
    p.add_argument("--worker", type=int)
    p.add_argument("--only", type=int, nargs="+")
    main(p.parse_args())
