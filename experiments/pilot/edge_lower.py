"""Follow the non-neutral reduction tail across the same release sample."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

import tilelang

from .assets import DATA
from .common import load_py
from .layout import BASE, LINE, NOTE
from .lower import compile_one, lower
from .releases import VERSIONS
from .report import RESULTS, save

FOLDER = DATA / "edges"


def inspect(out):
    root = out.parent / out.stem
    root.mkdir(parents=True, exist_ok=True)
    text = BASE.read_text().replace(LINE, NOTE+LINE)
    load = 'T.cast(A[bx * bM + i, k * bN + j], "float32")'
    assert text.count(NOTE) == text.count(load) == 1
    masked = text.replace(load, f"T.if_then_else(k * bN + j < N, {load}, T.float32(NEG))")
    jobs = []
    for name, source, cols in (("implicit", text, 50304), ("masked", masked, 50304),
                               ("prepad", text, 51200)):
        path = root / (name + ".py")
        path.write_text(source)
        kernel = load_py(f"edge_{name}", path)._logsumexp_kernel
        cuda, launch = lower(kernel, (128, cols, "float32", 2, 2048, 128, 4), "80")
        assert launch["blocks"] == 64 and launch["threads"] == 128
        stem = root / f"{name}_80"
        stem.with_suffix(".cu").write_text(cuda)
        info = dict(version=tilelang.__version__, case=name, n=cols, sm="80", **launch,
                    source_sha=hashlib.sha256(source.encode()).hexdigest(),
                    cuda_sha=hashlib.sha256(cuda.encode()).hexdigest())
        jobs.append((info, stem))
    with ThreadPoolExecutor(2) as pool:
        save(out, pool.map(compile_one, jobs))


def merge(out):
    rows = []
    for v in VERSIONS:
        with (FOLDER / f"{v}.csv").open() as f:
            group = list(csv.DictReader(f))
        assert len(group) == 3 and all(r["version"] == v for r in group)
        assert group[0]["source_sha"] == group[2]["source_sha"]
        assert group[0]["source_sha"] != group[1]["source_sha"]
        for row in group:
            row["same_as_implicit"] = row["cuda_sha"] == group[0]["cuda_sha"]
        rows.extend(group)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "edges.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge(args.out)
    else:
        inspect(args.out)
