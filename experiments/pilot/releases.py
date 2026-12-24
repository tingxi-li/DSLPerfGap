"""Static release scan. No CUDA device. Keep the three kernel definitions fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import re

import tilelang

from .assets import DATA
from .layout import patched
from .lower import cases, compile_one, lower
from .report import RESULTS, save

VERSIONS = ["0.1.6.post1", "0.1.6.post2", "0.1.7"] + [f"0.1.7.post{j}" for j in range(1, 4)]
VERSIONS += [f"0.1.{j}" for j in range(8, 17)]
FOLDER = DATA / "versions"


def metadata(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def series():
    for key, op, args in cases():
        if key in ("softmax", "log_softmax", "frag2048"):
            yield key, op, args
    annotation, _ = patched("release_" + tilelang.__version__)
    yield "layout", annotation._logsumexp_kernel, (8192, 16384, "float32", 2, 2048, 128, 4)


def inspect(output):
    directory = output.parent / output.stem
    directory.mkdir(parents=True, exist_ok=True)
    results, jobs = [], []
    for key, op, args in series():
        for sm in ("80", "90a"):
            src, launch = lower(op, args, sm)
            stem = directory / f"{key}_{sm}"
            stem.with_suffix(".cu").write_text(src)
            stores = [s.partition(" = ")[0] for s in src.splitlines()
                      if "C +" in s or s.strip().startswith("C[")]
            serial = re.search(r"threadIdx.x\) == 0.*?< 512;.*?uint4\*\)\(C \+", src, re.S)
            extent = re.search(r"float tile\[(\d+)\]", src)
            matrix = key in ("softmax", "log_softmax")
            distributed = any("threadIdx" in line for line in stores)
            if matrix:
                assert bool(serial) != distributed, (key, stores)
            row = dict(version=tilelang.__version__, ffi=metadata("apache-tvm-ffi"),
                       case=key, sm=sm, **launch, serial_store=int(bool(serial)) if matrix else None,
                       distributed_store=int(distributed) if matrix else None,
                       tile_floats=extent[1] if extent else None, all_reduce=int("AllReduce" in src),
                       cuda_sha=hashlib.sha256(src.encode()).hexdigest())
            print(key, sm, row["serial_store"], row["distributed_store"], row["tile_floats"], flush=True)
            results.append(row)
            if sm == "80":
                jobs.append((row, stem))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(compile_one, jobs))
    save(output, results)


def merge(output):
    results = []
    for v in VERSIONS:
        with (FOLDER / f"{v}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 8 and all(r["version"] == v for r in rows)
        results.extend(rows)
    output.mkdir(exist_ok=True, parents=True)
    save(output / "releases.csv", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--merge", action="store_true")
    args = cli.parse_args()
    if args.merge:
        merge(args.out)
    else:
        inspect(args.out)
