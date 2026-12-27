"""Additional external PRs. Each run uses a new Python process per pair."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .build import HERE, RESULTS
from .cohort import completed
from .fg_bench import SIDES, measure, trace, probe_status
from .replication_design import ACTIVE, changes, generate

FILES = ("replication_bench.py", "replication_design.py", "replication_frame.py", "bnb_build.py", "REPLICATION_INPUTS.md", "replication_ops.py",
         "replication.csv", "replication_frame.csv", "replication_inputs.csv", "REPLICATION.md",
         "HISTORY.md", "COHORT.md", "fg_bench.py", "fg_ops.py", "design.py",
         "gems_loader.py", "cohort.py", "build.py", "locked.sh")


def worker(pr, r, dest, probe=False, cases=None, schedule=None, extra_seed=0, batch="replication",
           files=FILES):
    import torch
    from experiments.pilot.common import session, sync_time, telemetry
    from .replication_ops import Revision
    from .replication_ops import make
    seed = 3_110_000_000 + r*100_000_000 + pr*5000 + extra_seed
    dev, *held = generate(pr)
    random.Random(9463+pr+100_000*r).shuffle(held)
    listed = schedule or [dev]+held
    selected = [d for d in listed if cases is None or d["index"] in cases]
    row = changes()[pr]
    with session(dest, seed, [str(HERE/f) for f in files]) as run, torch.cuda.stream(
            torch.cuda.default_stream()):
        target = [int(os.environ[k]) for k in ("SM_MHZ", "MEM_MHZ")]
        run.tags = dict(id=pr, run=r, batch="check_replication" if probe else batch)
        run.write("task", metadata=row, clocks=target, schedule=[d["index"] for d in selected])
        sources = {}
        for key in run.order(SIDES):
            sources[key] = Revision(row, SIDES[key])
        run.write("loaded", sources={k: v.hashes for k, v in sources.items()}, hw=telemetry())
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
        return worker(args.worker, args.run[0], args.out, args.probe, args.cases)
    folder = args.out or RESULTS / ("check_replication" if args.probe else "replication")
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    for r in ([0] if args.probe else args.run):
        ids = sorted(args.only or ACTIVE)
        random.Random(489714+r).shuffle(ids)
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
            cmd = [sys.executable, "-u", "-m", "experiments.merge.replication_bench", "--worker",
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
