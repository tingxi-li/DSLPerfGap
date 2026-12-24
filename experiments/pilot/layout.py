"""Lower a one-annotation intervention on the original logsumexp implementation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import time

import tilelang

from .assets import DATA, digest
from .common import load_py, ROOT
from .lower import STACKS, compile_one, lower
from .report import RESULTS, save

BASE = ROOT / "experiments/opt_kernels/logsumexp_opt.py"
LINE = "            T.fill(run_max, NEG)"
NOTE = ("            T.annotate_layout({tile: T.Fragment([bM, bN], "
        "forward_thread_fn=lambda i, j: (j // 4) % threads)})\n")


def patched(tag):
    folder = DATA / "codegen" / tag
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / "lse_layout.py"
    src = BASE.read_text()
    assert src.count(LINE) == 1
    code = src.replace(LINE, NOTE+LINE)
    dst.write_text(code)
    os.environ["_LSE_REEXEC"] = "1"
    module = load_py("lse_layout", dst)
    return module, list(difflib.unified_diff(src.splitlines(), code.splitlines(), n=1))


def main(args):
    tag = STACKS[tilelang.__version__]
    module, diff = patched(tag)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, snippets = [], dict(diff=diff, parent_sha=digest(BASE))
    for arch in ("80", "90a"):
        start = time.perf_counter()
        cuda, launch = lower(module._logsumexp_kernel, (8192, 16384, "float32", 2, 2048, 128, 4), arch)
        info = dict(version=tilelang.__version__, case="layout", sm=arch, **launch,
                    lower_s=round(time.perf_counter()-start, 4),
                    cuda_sha=hashlib.sha256(cuda.encode()).hexdigest())
        stem = DATA / "codegen" / tag / f"layout_{arch}"
        stem.with_suffix(".cu").write_text(cuda)
        assert "float tile[32]" in cuda and "tl::AllReduce" in cuda
        for name in ("layout", "frag2048"):
            key = f"{name}_{arch}"
            source = (stem.parent / f"{key}.cu").read_text()
            snippets[key] = [s.strip() for s in source.splitlines() if
                             re.search(r"float tile\[|= .*AllReduce|= .*\(A \+|for \(int rv |C\[", s)]
        jobs.append((info, stem))
    (args.out / f"layout_{tag}.json").write_text(json.dumps(snippets, indent=2)+"\n")
    with ThreadPoolExecutor(2) as pool:
        save(args.out / f"layout_{tag}.csv", list(pool.map(compile_one, jobs)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    main(cli.parse_args())
