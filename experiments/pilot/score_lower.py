"""Generate common-driver binaries for a real per-token scoring workload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import os
from pathlib import Path
import time

import tilelang

from .assets import DATA
from .common import load_py
from .layout import BASE, NOTE, LINE
from .lower import STACKS, compile_one, lower
from .report import RESULTS, save
from .score_assets import VOCAB


def build(out):
    tag = STACKS[tilelang.__version__]
    root = DATA / "scoring" / tag
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["_LSE_REEXEC"] = "1"
    original = BASE.read_text()
    assert original.count(LINE) == 1
    jobs = []
    for variant in ("auto", "layout", "masked"):
        path = root / (variant + ".py")
        text = original if variant == "auto" else original.replace(LINE, NOTE+LINE)
        if variant == "masked":
            load = 'T.cast(A[bx * bM + i, k * bN + j], "float32")'
            assert text.count(load) == 1
            text = text.replace(load, f"T.if_then_else(k * bN + j < N, {load}, T.float32(NEG))")
        path.write_text(text)
        print("".join(difflib.unified_diff(original.splitlines(True), text.splitlines(True), n=0)))
        kernel = load_py(f"scoring_{variant}", path)._logsumexp_kernel
        for m, n in [(128, VOCAB), (2048, VOCAB), (128, 50304)]:
            if variant == "masked" and n == VOCAB:
                continue
            key = f"{variant}_{m}_{n}"
            start = time.perf_counter()
            cuda, launch = lower(kernel, (m, n, "float32", 2, 2048, 128, 4), "80")
            assert launch["blocks"] == m//2 and launch["threads"] == 128
            stem = root / f"{key}_80"
            stem.with_suffix(".cu").write_text(cuda)
            info = dict(case=key, sm="80", version=tilelang.__version__, m=m, n=n, variant=variant,
                        **launch, lower_s=round(time.perf_counter()-start, 4),
                        cuda_sha=hashlib.sha256(cuda.encode()).hexdigest())
            jobs.append((info, stem))
    with ThreadPoolExecutor(2) as pool:
        save(out / f"scoring_{tag}.csv", list(pool.map(compile_one, jobs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    build(p.parse_args().out)
