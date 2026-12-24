"""Measure first-call cost and specialization of the 108 observed GroupNorm shapes."""
import argparse
import hashlib
import os
import random
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl

from .assets import REV, digest, ensure_swe
from .budget import DIRS
from .common import RESULTS, load_py, session, sync_time
from .group_norm import ENTRY, WHERE, operators, specialized
from .report import read


@triton.jit
def _prime(ptr):
    tl.store(ptr, 1.0)


def partial_variant(directory, param):
    source = (WHERE / "target.py").read_text()
    key = f"    {param},  #"
    assert source.count(key) == 1
    path = Path(directory) / f"gn_{param}.py"
    path.write_text(source.replace(key, f"    {param}: tl.constexpr,  #"))
    return load_py(path.stem, path).optimized_impl


def build(directory):
    ops = operators()
    ops["span"] = partial_variant(directory, "hidden_size")
    ops["channels"] = partial_variant(directory, "channels_per_group")
    ops["static"] = specialized(directory)
    return ops


def first_calls(run, ops, group, steady, rng):
    def draw(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float32)

    kernel = "_group_norm_forward_kernel"
    x = draw(*group["shape"])
    channels = x.size(1)
    args = dict(X=x, W=draw(channels), B=draw(channels), num_channels=channels,
                num_groups=group["groups"], eps=group["eps"])
    jobs = {a: partial(f, **args) for a, f in ops.items()}
    # Prime equivalent allocations, outside the timer. Results are retained
    # through all five equality checks.
    tmp = [(torch.empty_like(x), *[torch.empty(x.size(0), group["groups"], device=x.device)
                                  for _ in range(2)]) for _ in jobs]
    del tmp
    outputs = {}
    device = torch.cuda.current_device()
    for name in rng.sample(list(jobs), len(jobs)):
        jit = ops[name].__globals__[kernel]
        before = set(jit.device_caches[device][0]) if device in jit.device_caches else set()
        start = sync_time()
        outputs[name] = jobs[name]()
        seconds = sync_time()-start
        cache = jit.device_caches[device][0]
        created = set(cache) - before
        assert len(created) <= 1
        binary = None
        if created:
            obj = cache[created.pop()]
            binary = hashlib.sha256(obj.asm["cubin"]).hexdigest()
        run.write("startup", arm=name, wall_s=seconds, cubin=binary, kernels=len(cache))
    for name, values in outputs.items():
        exact = [torch.equal(a, b) for a, b in zip(values, outputs["source"], strict=True)]
        run.write("check", arm=name, exact=exact)
    if steady:
        graphs = run.capture(jobs, "shape", warm=2)
        run.bench({a: g[0] for a, g in graphs.items()}, "shape", blocks=21, prep="evict")


@torch.inference_mode()
def worker(args):
    run_id = args.run
    path = args.out / f"shapes{run_id}.jsonl.gz"
    source = read(path)
    plans = [r for r in source if r["kind"] == "decision"]
    assert len(plans) == 9 and all(len(r["groups"]) == 12 for r in plans)
    assert triton.knobs.cache.dir == os.environ["TRITON_CACHE_DIR"]
    ops = build(args.variants)
    files = ["specialize.py", "SPECIALIZE.md", "group_norm.py", "budget.py"]
    log = args.out / f"special_{args.cache}{run_id}.jsonl.gz"
    rng = random.Random(838011+run_id)
    with session(log, 436127+run_id, files) as run:
        run.write("startup_plan", run=run_id, cache=args.cache, external=REV, entry=ENTRY,
                  sha=digest(path), prior_files=args.prior, arms=list(ops), order_seed=838011+run_id)
        _prime[(1,)](torch.empty(1, device="cuda"))
        run.write("prime", complete=sync_time()-run.t0)
        for setting in plans:
            for group in setting["groups"]:
                run.tags = dict(pixels=setting["pixels"], batch=setting["batch"], index=group["index"],
                                elements=group["elements"])
                first_calls(run, ops, group, args.cache == "reuse", rng)
            print(args.cache, run_id, setting["pixels"], setting["batch"], flush=True)
        run.tags = {}
        count = sum(p.is_file() for name in DIRS for p in Path(os.environ[name]).rglob("*"))
        run.write("files", after=count)


def launch(args):
    ensure_swe()
    with TemporaryDirectory(prefix="special-") as folder:
        env = dict(os.environ, TMPDIR=folder)
        for i, name in enumerate(DIRS):
            sub = Path(folder) / str(i)
            sub.mkdir()
            env[name] = str(sub)
        for cache in ("fresh", "reuse"):
            n = sum(p.is_file() for name in DIRS for p in Path(env[name]).rglob("*"))
            assert (cache == "fresh") == (n == 0)
            subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.specialize",
                            "--out", str(args.out), "--run", str(args.run), "--cache", cache,
                            "--variants", folder, "--prior", str(n)], env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=int, choices=(0, 1))
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--cache", choices=("fresh", "reuse"))
    p.add_argument("--variants", type=Path)
    p.add_argument("--prior", type=int)
    opt = p.parse_args()
    if opt.cache is None:
        launch(opt)
    else:
        worker(opt)
