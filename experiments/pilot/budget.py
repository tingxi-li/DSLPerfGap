"""Time complete, pre-ordered screening traces with fresh and reused disk caches."""
import argparse
import gc
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .report import HERE, RESULTS, read
from .schedule import CACHES, filename, read_rows

DIRS = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH", "CUDA_CACHE_PATH")


def worker(args, job):
    import torch
    from torch._inductor.runtime.cache_dir_utils import cache_dir
    from triton import knobs

    from .assets import ENTRIES, REV
    from .common import load_py, session, sync_time
    from .external import WORKER_REV, harness, measure, message

    assert knobs.cache.dir == os.environ["TRITON_CACHE_DIR"]
    assert cache_dir() == os.environ["TORCHINDUCTOR_CACHE_DIR"]
    entry = job["entry"]
    util = harness()
    directory = ENTRIES / entry
    infra = load_py("task_infra", directory / "infra.py")
    source = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    cases = {int(r["index"]): r for r in read_rows(HERE / "matrix.csv") if r["entry"] == entry}
    seq = list(map(int, job["sequence"].split()))
    assert len(seq) == len(cases) == 6 and set(seq) == set(cases)
    assert cases[seq[0]]["size_rank"] == "0"
    seed = 2110000000 + int(entry.split("/")[1])*10000
    files = ["external.py", "EXTERNAL.md", "matrix.csv", "sample.py",
             "BUDGET.md", "budget.py", "schedule.py", "schedule.csv"]
    with session(args.out, seed, files) as run:
        run.tags = dict(entry=entry, pair=int(job["pair"]), policy=job["policy"], cache=args.cache)
        run.write("trace", rev=REV, harness=WORKER_REV, baseline=job["baseline"], sequence=seq,
                  prior_files=args.prior, directories=list(DIRS))
        torch._dynamo.config.recompile_limit = 32
        functions = dict(direct=source, target=target)
        if job["baseline"] == "compile":
            assert cases[seq[0]]["source"] == "pytorch"
            functions["compile"] = torch.compile(source)
        origin = last = sync_time()
        for position, idx in enumerate(seq):
            w = infra.FULL_WORKLOADS[idx]
            assert w.name == cases[idx]["name"]
            run.tags.update(position=position, index=idx, workload=w.name)
            case_seed = seed+100*idx
            run.rng.seed(case_seed)
            try:
                measure(run, util, infra, w, functions, case_seed)
            except Exception as exc:
                run.write("failed", error=message(exc))
            peak = torch.cuda.max_memory_allocated()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            end = sync_time()
            run.write("cost", elapsed_s=end-last, since_start_s=end-origin, allocated=peak)
            last = end
        run.write("files", after=sum(p.is_file() for name in DIRS for p in Path(os.environ[name]).rglob("*")))


def execute(args, job):
    paths = [args.out / filename(job, name) for name in CACHES]
    if all(p.exists() for p in paths):
        for p in paths:
            read(p)
        return
    if any(p.exists() for p in paths):
        raise RuntimeError(f"Incomplete cache pair {paths}. Archive both before rerunning.")
    with TemporaryDirectory(prefix="screen-") as tmp:
        env = dict(os.environ, TMPDIR=tmp)
        for i, name in enumerate(DIRS):
            sub = Path(tmp) / str(i)
            sub.mkdir()
            env[name] = str(sub)
        for cache, path in zip(CACHES, paths, strict=True):
            prior = sum(p.is_file() for name in DIRS for p in Path(env[name]).rglob("*"))
            if (cache == "fresh") != (prior == 0):
                raise RuntimeError(f"Unexpected file count before {cache}: {prior}")
            start = perf_counter()
            print("starting", job["pair"], job["entry"], job["policy"], cache, prior, flush=True)
            subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.budget",
                            "--worker", job["pair"], "--out", str(path), "--cache", cache,
                            "--prior", str(prior)], env=env, check=True, timeout=1200)
            data = read(path)
            print("finished", job["pair"], cache, round(perf_counter()-start, 2),
                  sum(r["kind"] == "time" for r in data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0, help="First pair, inclusive")
    p.add_argument("--end", type=int, help="Last pair, exclusive")
    p.add_argument("--out", type=Path, default=RESULTS / "budget")
    p.add_argument("--worker", type=int)
    p.add_argument("--cache", choices=CACHES)
    p.add_argument("--prior", type=int)
    args = p.parse_args()
    pairs = read_rows(HERE / "schedule.csv")
    if args.worker is not None:
        worker(args, pairs[args.worker])
    else:
        from .assets import ensure_swe
        from .external import harness
        ensure_swe()
        harness()
        for item in pairs[args.start:args.end]:
            execute(args, item)
