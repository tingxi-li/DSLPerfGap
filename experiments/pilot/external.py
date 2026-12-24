"""Run immutable, PR-derived pairs on their own workload generators.

Each process measures a single PR. See EXTERNAL.md for the decision protocol.
"""
import argparse
import csv
import gc
import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from .assets import ENTRIES, REV, SWE, DATA, ensure_swe
from .common import HERE, RESULTS, session, sync_time, telemetry, load_py

HARNESS = DATA / "harness"
WORKER_REV = "347c8188ab124311ecf535f81c43a86533cde012"


def harness():
    if not HARNESS.exists():
        subprocess.run(["git", "clone", "--no-checkout",
                        "https://github.com/IBM/swe-kernel-bench-harness.git", HARNESS], check=True)
        subprocess.run(["git", "-C", HARNESS, "checkout", "--detach", WORKER_REV], check=True)
    if (subprocess.check_output(["git", "-C", HARNESS, "rev-parse", "HEAD"],
                                text=True).strip() != WORKER_REV or
            subprocess.check_output(["git", "-C", HARNESS, "status", "--porcelain"])):
        raise RuntimeError("Use clean pinned benchmark harness")
    sys.path.insert(0, str(SWE / "src/swe_kernel_bench"))
    return load_py("bench_utils", HARNESS / "src/swe_kernel_bench_harness/bench_utils.py")


def message(err):
    return f"{type(err).__name__}: {str(err).strip()[:350]}"


def clean(row):
    return {k: v if not isinstance(v, float) or math.isfinite(v) else None for k, v in row.items()}


def measure(run, util, infra, w, functions, seed):
    """Collect a fresh input per pair. Preparation and clones precede events."""
    funcs = dict(functions)
    costs = {}
    count = 21
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    samples = {k: [] for k in funcs}
    orders = []
    checks = {k: [] for k in funcs if k != "direct"}
    for j in range(count+3):
        random.seed(seed+j)
        np.random.seed(seed+j)
        torch.manual_seed(seed+j)
        args = infra.generate_inputs(w, device="cuda")
        results = {}
        order = run.order(funcs)
        if j >= 3:
            orders.append(order)
        for i, name in enumerate(order):
            # Last participant can consume the original arguments. The
            # others get independent copies, preserving aliases and strides.
            values = args if i == len(order)-1 else util.clone_args(args)
            try:
                if j < 3:
                    warm = sync_time()
                    output = util.invoke(funcs[name], values)
                    costs[name] = costs.get(name, 0) + sync_time()-warm
                else:
                    torch.cuda._sleep(1000000)
                    run.scratch.fill_(j)
                    start.record()
                    output = util.invoke(funcs[name], values)
                    end.record()
                    end.synchronize()
                    samples[name].append(round(start.elapsed_time(end)*1e3, 6))
                if 3 <= j < 13:
                    results[name] = output
                del output
            except Exception as exc:
                if name != "compile":
                    raise
                run.write("unavailable", arm=name, error=message(exc))
                del funcs[name]
            del values
        if results:
            for key in results.keys() - {"direct"}:
                check = util.check_correctness(results["direct"], results[key],
                                               tolerance_from_reference_only=False)
                checks[key].append(clean(check))
        del args, results
    valid = {k: len(rows) == 10 and all(row["passed"] for row in rows) for k, rows in checks.items()}
    run.write("time", samples={k: samples[k] for k in funcs},
              order=[[k for k in seq if k in funcs] for seq in orders], phase="external",
              hw=telemetry(), seed=seed, checks=checks, valid=valid, setup_s=costs)


def worker(args, entry, case_list, dest):
    util = harness()
    directory = ENTRIES / entry
    infra = load_py("task_infra", directory / "infra.py")
    direct = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    seed = 701 + args.run*10000000 + int(entry.split("/")[1])*100
    files = ["external.py", "EXTERNAL.md", "matrix.csv", "sample.py"]
    with session(dest, seed, files) as run:
        run.tags = dict(entry=entry, run=args.run)
        run.write("tasks", rev=REV, harness=WORKER_REV)
        torch._dynamo.config.recompile_limit = 32
        functions = dict(direct=direct, target=target)
        if case_list[0]["source"] == "pytorch":
            functions["compile"] = torch.compile(direct)
        # Pay the development compile first. Randomize later cases so
        # reuse of specializations does not always favor the same policy.
        for case in [case_list[0]] + run.order(case_list[1:]):
            idx = int(case["index"])
            w = infra.FULL_WORKLOADS[idx]
            assert w.name == case["name"]
            run.tags.update(index=idx, workload=w.name)
            print(entry, args.run, w.name, flush=True)
            start = sync_time()
            try:
                if entry == "NVIDIA_TensorRT-LLM/14869/e0" and w.state == "ssm":
                    need = (w.num_layers*w.max_batch_size*w.num_draft_steps*
                            w.num_heads*w.head_dim*w.d_state*4)
                    if need > torch.cuda.get_device_properties(0).total_memory:
                        raise MemoryError(f"generator's single FP32 input needs {need} bytes")
                measure(run, util, infra, w, functions, seed + 1000*idx)
            except Exception as exc:
                print(message(exc), flush=True)
                run.write("failed", error=message(exc))
            run.write("cost", elapsed_s=sync_time()-start, allocated=torch.cuda.max_memory_allocated())
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def main(args):
    matrix = {}
    with (HERE / "matrix.csv").open() as f:
        for row in csv.DictReader(f):
            matrix.setdefault(row["entry"], []).append(row)
    if args.worker:
        entry = args.worker
        return worker(args, entry, matrix[entry], args.out)
    ensure_swe()
    harness()
    args.out.mkdir(exist_ok=True, parents=True)
    for entry in matrix:
        if args.only and entry.split("/")[1] not in args.only:
            continue
        dest = args.out / f"{entry.split('/')[1]}-{args.run}.jsonl.gz"
        if dest.exists():
            with gzip.open(dest, "rt") as f:
                if json.loads(list(f)[-1])["kind"] == "done":
                    continue
            raise RuntimeError(f"Incomplete run {dest}")
        t0 = time.perf_counter()
        try:
            result = subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.external",
                                     "--worker", entry, "--run", str(args.run), "--out", dest],
                                    timeout=1200)
            print("status", entry, result.returncode, round(time.perf_counter()-t0, 2), flush=True)
        except subprocess.TimeoutExpired:
            print("timeout", entry, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS / "external")
    p.add_argument("--only", nargs="*")
    p.add_argument("--worker")
    main(p.parse_args())
