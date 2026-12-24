"""Rerun the eligible PyTorch-source matrix forcing static shapes for torch.compile."""
import argparse
import gc
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

from .assets import ENTRIES, REV, ensure_swe
from .common import HERE, RESULTS, load_py, session, sync_time
from .external import WORKER_REV, harness, measure, message
from .report import read
from .schedule import read_rows


def worker(args, cases):
    util = harness()
    entry = args.worker
    directory = ENTRIES / entry
    infra = load_py("task_infra", directory / "infra.py")
    direct = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    seed = 701 + args.run*10000000 + int(entry.split("/")[1])*100
    files = ["fixed.py", "FIXED.md", "external.py", "EXTERNAL.md", "schedule.py", "matrix.csv", "sample.py"]
    with session(args.out, seed, files) as run:
        run.tags = dict(entry=entry, run=args.run)
        run.write("tasks", rev=REV, harness=WORKER_REV, dynamic=False)
        torch._dynamo.config.recompile_limit = 32
        funcs = dict(direct=direct, target=target, compile=torch.compile(direct, dynamic=False))
        for row in [cases[0], *run.order(cases[1:])]:
            idx = int(row["index"])
            workload = infra.FULL_WORKLOADS[idx]
            assert workload.name == row["name"]
            run.tags.update(index=idx, workload=workload.name)
            print(entry, args.run, workload.name, flush=True)
            start = sync_time()
            try:
                measure(run, util, infra, workload, funcs, seed+1000*idx)
            except Exception as exc:
                run.write("failed", error=message(exc))
                print(message(exc), flush=True)
            run.write("cost", elapsed_s=sync_time()-start, allocated=torch.cuda.max_memory_allocated())
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def launch(args):
    tasks = defaultdict(list)
    for row in read_rows(HERE / "matrix.csv"):
        if row["source"] == "pytorch" and row["entry"].split("/")[1] not in ("12642", "14869"):
            tasks[row["entry"]].append(row)
    assert len(tasks) == 16 and all(len(items) == 6 for items in tasks.values())
    if args.worker:
        return worker(args, tasks[args.worker])
    ensure_swe()
    harness()
    for entry in tasks:
        out = args.out / f"fixed-{entry.split('/')[1]}-{args.run}.jsonl.gz"
        if out.exists():
            read(out)
            continue
        subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.fixed", "--worker", entry,
                        "--out", str(out), "--run", str(args.run)], check=True, timeout=1800)
        print("finished", entry, args.run, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path, default=RESULTS / "fixed")
    launch(parser.parse_args())
