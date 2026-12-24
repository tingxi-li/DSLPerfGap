"""Reverse the AWQ development and transfer workloads in fresh compiler processes."""
import argparse
import gc
import os
import random
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import ENTRIES, REV, ensure_swe
from .budget import DIRS
from .report import HERE, RESULTS, read
from .schedule import read_rows

ENTRY = "vllm-project_vllm/7386/e1"
FLAGS = {"default": None, "static": False, "dynamic": True}
ORDERS = {"large": (8, 6, 5), "medium": (6, 8, 5)}
METRICS = ("compile_id", "guard_count", "shape_env_guard_count", "graph_op_count",
           "graph_input_count", "entire_frame_compile_time_s", "fail_type")


def worker(args):
    import torch
    from torch._dynamo.utils import get_compilation_metrics

    from .common import load_py, session, sync_time
    from .external import WORKER_REV, harness, measure, message

    labels = {int(row["index"]): row["name"] for row in read_rows(HERE / "matrix.csv") if row["entry"] == ENTRY}
    directory = ENTRIES / ENTRY
    util = harness()
    infra = load_py("task_infra", directory / "infra.py")
    direct = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    files = ["ORDER.md", "awq.py", "budget.py", "matrix.csv", "external.py", "EXTERNAL.md", "schedule.py"]
    seq = ORDERS[args.first]
    seed = 2837810000 + args.run*100000
    with session(args.out, seed, files) as run:
        run.tags = dict(entry=ENTRY, run=args.run, first=args.first, mode=args.mode)
        run.write("tasks", rev=REV, harness=WORKER_REV, sequence=seq, cache_dirs=DIRS)
        torch._dynamo.config.recompile_limit = 32
        compiled = torch.compile(direct, dynamic=FLAGS[args.mode])
        funcs = dict(direct=direct, target=target, compile=compiled)
        for pos, idx in enumerate(seq):
            case = infra.FULL_WORKLOADS[idx]
            assert case.name == labels[idx] and case.qweight_rows == 3584 and case.group_size == 128
            run.tags.update(position=pos, index=idx, workload=case.name, columns=case.qweight_cols)
            case_seed = seed+100*idx
            run.rng.seed(case_seed)
            count = len(get_compilation_metrics())
            start = sync_time()
            try:
                measure(run, util, infra, case, funcs, case_seed)
            except Exception as exc:
                print(message(exc))
                run.write("failed", error=message(exc))
            elapsed = sync_time()-start
            metrics = [{k: getattr(m, k) for k in METRICS} for m in get_compilation_metrics()[count:]]
            run.write("cost", elapsed_s=elapsed, allocated=torch.cuda.max_memory_allocated(), metrics=metrics)
            print(args.run, args.mode, args.first, case.name, len(metrics), round(elapsed, 3), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def launch(args):
    ensure_swe()
    configs = list(product(FLAGS, ORDERS))
    random.Random(62127+args.run).shuffle(configs)
    for mode, first in configs:
        dest = args.out / f"awq_{mode}_{first}{args.run}.jsonl.gz"
        if dest.exists():
            read(dest)
            continue
        with TemporaryDirectory(prefix="awq-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            for i, name in enumerate(DIRS):
                sub = Path(tmp) / str(i)
                sub.mkdir()
                env[name] = str(sub)
            subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.awq",
                            "--run", str(args.run), "--out", str(dest), "--mode", mode,
                            "--first", first], env=env, check=True, timeout=1200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--first", choices=ORDERS)
    p.add_argument("--mode", choices=FLAGS)
    opt = p.parse_args()
    if opt.first:
        worker(opt)
    else:
        launch(opt)
