"""Validate and time unmodified pre- and post-merge modules.

Run in a fresh child for each (PR, pass). No before/after timing is produced
in --probe mode. The probe is also useful for archiving unsupported cases.
"""
import argparse
import gc
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from .build import HERE, CACHE, RESULTS
from .cohort import completed
from .fg_design import FAMILY, generate
from .gems_loader import Revision
from .snapshots import history

FILES = ("fg_bench.py", "fg_design.py", "fg_ops.py", "gems_loader.py", "snapshots.py",
         "history.csv", "history_inputs.csv", "HISTORY.md", "COHORT.md", "design.py",
         "cohort.py", "build.py", "locked.sh")
SIDES = {"old": "before", "new": "after"}


def trace():
    return traceback.format_exc(limit=12)[-4500:]


def compare(x, y):
    import torch
    from .fg_ops import F, H, B, E
    tol = {F: .0001, H: .01, B: .02}
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        xs, ys = [a if isinstance(a, (list, tuple)) else (a,) for a in (x, y)]
        if len(xs) != len(ys) or not all(isinstance(a, torch.Tensor) for a in (*xs, *ys)):
            return dict(passed=False, exact=False, error="outputs differ or unsupported")
        parts = [compare(a, b) for a, b in zip(xs, ys)]
        return dict(passed=all(p["passed"] for p in parts), exact=all(p["exact"] for p in parts),
                    outputs=parts)
    if x.shape != y.shape or x.dtype != y.dtype:
        return dict(passed=False, exact=False, error=f"{x.shape} {x.dtype} vs {y.shape} {y.dtype}")
    if x.dtype == E:
        x, y = x.view(torch.uint8), y.view(torch.uint8)
    if not torch.is_floating_point(x):
        good = torch.equal(x, y)
        return dict(passed=good, exact=good, tol=0)
    t = tol[x.dtype]
    maximum = 0.
    bad = 0
    k = max(1, (2**24)//max(1, x.numel()//max(1, x.size(0)))) if x.ndim else 0
    for a, b in (zip(x.split(k), y.split(k)) if k else [(x, y)]):
        a, b = a.float(), b.float()
        delta = (a-b).abs()
        val = delta.max().item()
        if not math.isfinite(val):
            return dict(passed=False, exact=False, error="nonfinite")
        maximum = max(maximum, val)
        bad += int((delta > t + t*b.abs()).sum().item())
    return dict(passed=bad == 0, exact=maximum == 0, max_abs_error=maximum, tol=t, bad=bad)


def check(out, gold):
    results = {key: compare(val, gold) for key, val in out.items()}
    if len(out) == 2:
        results["pair"] = compare(out["new"], out["old"])
    passed = len(out) == 2 and all(v["passed"] for v in results.values())
    return dict(passed=passed, checks=results)


def measure(run, pr, params, seed, sources, probe=False, blocks=31, ncheck=10, adapter=None):
    import numpy as np
    import torch
    from .fg_ops import make
    make = adapter or make
    from experiments.pilot.common import sync_time, telemetry
    order_rng = random.Random(seed)
    vals, warm = ({key: [] for key in SIDES}, {key: 0. for key in SIDES})
    checks, orders, snapshots, errors = [], [], {}, {}
    # Prospective ORDER diagnostic. No device operations or extra sync.
    charge = run.tags.get("batch","").startswith("order-")
    elapsed = {}
    if charge:
        start_pairs = time.perf_counter()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in events:
        e.record()
    for j in ([0] if probe else range(-3, blocks)):
        verify = 0 <= j < ncheck
        seq = list(SIDES)
        order_rng.shuffle(seq)
        out, gold = {}, None
        if j >= 0:
            orders.append(seq)
        for arm in seq:
            if arm not in sources:
                errors[arm] = "load failure"
                continue
            src = sources[arm]
            random.seed(seed+j)
            np.random.seed(seed+j)
            torch.manual_seed(seed+j)
            fn, ref = make(pr, params, src.mod, SIDES[arm])
            if verify and gold is None:
                gold = ref()
            try:
                with src.selected():
                    if probe or j < 0:
                        t0 = sync_time()
                        result = fn()
                        warm[arm] += sync_time()-t0
                    else:
                        torch.cuda._sleep(1_000_000)
                        run.scratch.fill_(j)
                        events[0].record()
                        result = fn()
                        events[1].record()
                        events[1].synchronize()
                        dt = events[0].elapsed_time(events[1])*1e3
                        if not math.isfinite(dt) or dt <= 0:
                            raise ValueError(dt)
                        vals[arm].append(round(dt, 6))
                if verify:
                    out[arm] = result
                del result
            except Exception:
                errors[arm] = trace()
            del fn, ref
        if verify:
            checks.append(check(out, gold))
        del out, gold
        if errors:
            break
        if charge and j in (13, 30):
            elapsed["prefix"+str(j+1)] = time.perf_counter()-start_pairs
        if j in (-1, 9, blocks-1):
            snapshots[j] = telemetry()
    ok = not errors and all(v["passed"] for v in checks)
    if probe or errors:
        run.write("probe" if probe else "failed", seed=seed, errors=errors, checks=checks,
                  valid=ok, hw=telemetry())
    else:
        run.write("time", seed=seed, phase="history", samples=vals, order=orders, checks=checks,
                  valid=ok, setup_s=warm, snapshots=snapshots, hw=telemetry(), **elapsed)
    return ok, {k: v.splitlines()[-1][:180] for k, v in errors.items()}


def worker(pr, r, dest, probe=False, cases=None, schedule=None, extra_seed=0, batch="history",
           files=FILES):
    import torch
    from experiments.pilot.common import session, sync_time, telemetry
    from .fg_ops import make  # load before measuring
    assert os.environ["GEMS_VENDOR"] == "nvidia"
    if pr == 1174:
        raise ValueError("FlagGems #1174 withdrawn, see WITHDRAWAL.md")
    row = history()[pr]
    seed = 1_500_000_000 + 100_000_000*r + 5_000*pr + extra_seed
    dev, *held = generate(pr)
    random.Random(813+pr+100_000*r).shuffle(held)
    listed = schedule or [dev]+held
    selected = [row for row in listed if cases is None or row["index"] in cases]
    with session(dest, seed, [str(HERE / f) for f in files]) as run, torch.cuda.stream(
            torch.cuda.default_stream()):
        target = [int(os.environ[k]) for k in ("SM_MHZ", "MEM_MHZ")]
        run.tags = dict(id=pr, run=r, batch="probe" if probe else batch)
        run.write("task", metadata=row, clocks=target, backend=os.environ["GEMS_VENDOR"],
                  sqlalchemy=importlib.metadata.version("sqlalchemy"),
                  schedule=[d["index"] for d in selected])
        sources, errors = {}, {}
        for key in run.order(SIDES):
            side = SIDES[key]
            try:
                sources[key] = Revision(row, side, CACHE / "fg" / row[side])
            except Exception:
                errors[key] = trace()
                print("LOAD", pr, key, errors[key].splitlines()[-1][:150])
        run.write("loaded", errors=errors, hw=telemetry())
        torch.cuda.reset_peak_memory_stats()
        for d in selected:
            idx = d["index"]
            run.tags.update(index=idx, workload=d["name"])
            t0 = sync_time()
            try:
                ok, err = measure(run, pr, json.loads(d["params"]), seed + 100*idx, sources, probe)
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


def probe_status(folder, pr):
    with gzip.open(folder / f"{pr}-0.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert rows[-1]["kind"] == "done"
    checked = {r["index"]: r for r in rows if r["kind"] in ("probe", "failed")}
    assert sorted(checked) == list(range(13))
    return [i for i, r in checked.items() if r.get("valid")]


def main(args):
    if args.worker is not None:
        return worker(args.worker, args.run[0], args.out, args.probe, args.cases)
    folder = args.out or RESULTS / ("preflight" if args.probe else "history")
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    for r in ([0] if args.probe else args.run):
        ids = sorted(i for i in (args.only or FAMILY) if i != 1174)
        random.Random(18251+r).shuffle(ids)
        for pr in ids:
            cases = args.cases
            if not args.probe and args.checked:
                good = probe_status(args.checked, pr)
                cases = [i for i in good if cases is None or i in cases]
                if not cases:
                    print("No matching usable pairs", pr)
                    continue
            dest = folder / f"{pr}-{r}.jsonl.gz"
            if completed(dest):
                continue
            start = time.perf_counter()
            cmd = [sys.executable, "-u", "-m", "experiments.merge.fg_bench", "--worker",
                   str(pr), "--run", str(r), "--out", str(dest)]
            if args.probe:
                cmd += ["--probe"]
            if cases:
                cmd += ["--cases", *map(str, cases)]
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
    p.add_argument("--cases", type=int, nargs="+")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--checked", type=Path)
    p.add_argument("--out", type=Path)
    main(p.parse_args())
