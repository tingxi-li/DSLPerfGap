"""Pre-build native PyTorch extensions on CPU. No calls to either benchmark arm."""
import argparse
import ast
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.pilot.assets import ENTRIES, DATA, ensure_swe

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = Path(os.environ.get("MERGE_CACHE", DATA / "merge-cache")).resolve()
# Zero-based indices in v0.1.1. See frame.csv for source and exclusions.
NATIVE = (7, 8, 9, 10, 11, 13, 17, 18, 33, 34, 35, 36, 41, 44, 45, 47,
          48, 49, 50, 53, 54, 76, 78, 79, 82, 83, 85, 91, 98, 99, 100, 102,
          105, 106, 108, 112, 116, 117, 122, 123, 125, 126, 129, 131, 136, 138,
          139, 140, 149, 151, 153, 155, 156)


def entries():
    return [r["entry_id"] for r in json.loads((ENTRIES / "manifest.json").read_text())["entries"]]


def setup(idx):
    """Use separate directories, even for pairs with the same extension names."""
    base = CACHE / "ext" / str(idx)
    for kind in ("TMPDIR", "TORCH_EXTENSIONS_DIR", "TORCH_EXTENSIONS_DIR_SOURCE",
                 "TORCH_EXTENSIONS_DIR_TARGET"):
        p = base / kind
        p.mkdir(parents=True, exist_ok=True)
        os.environ[kind] = str(p)
    import tempfile
    tempfile.tempdir = os.environ["TMPDIR"]


def prepare(idx):
    setup(idx)
    from experiments.pilot.common import load_py
    d = ENTRIES / entries()[idx]
    infra = load_py("task_infra", d / "infra.py")
    for side in ["source", "target"]:
        path = d / (side + ".py")
        code = path.read_text()
        if "load_inline" not in code:
            continue
        mod = load_py("task_" + side, path)
        for node in ast.parse(code).body:
            if isinstance(node, ast.FunctionDef) and "load_inline(" in ast.unparse(node):
                loader = getattr(mod, node.name)
                if idx == 79:
                    for width in sorted({w.item_size for w in infra.FULL_WORKLOADS}):
                        loader(width * 2, float(os.environ["TORCH_CUDA_ARCH_LIST"]) >= 9.0)
                else:
                    loader()


def build(idx):
    directory = CACHE / "build-logs"
    directory.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with (directory / f"{idx}.log").open("w") as out:
        p = subprocess.run([sys.executable, "-m", "experiments.merge.build",
                            "--worker", str(idx)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                           stdout=out, stderr=subprocess.STDOUT)
    print(idx, "ok" if p.returncode == 0 else "error", round(time.monotonic()-start, 3),
          flush=True)
    return p.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--only", type=int, nargs="+")
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    if args.worker is not None:
        prepare(args.worker)
    else:
        ensure_swe()
        with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
            results = list(pool.map(build, args.only or NATIVE))
        sys.exit(int(any(results)))
