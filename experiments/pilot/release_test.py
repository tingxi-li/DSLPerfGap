"""Execute all sm80 release images through a single, paired driver on the A100."""
import argparse
import csv
from pathlib import Path

import torch

from .common import RESULTS, session
from .assets import digest
from .releases import FOLDER, VERSIONS
from .version_test import Loaded, collect


@torch.inference_mode()
def measure(run, args):
    run.write("table", sha=digest(args.out / "releases.csv"))
    with (args.out / "releases.csv").open() as f:
        info = {(x["version"], x["case"]): x for x in csv.DictReader(f) if x["sm"] == "80"}
    assert len(info) == 4*len(VERSIONS)
    cases = ("log_softmax", "softmax", "logsumexp")
    for op in (cases if args.run == 0 else reversed(cases)):
        run.tags = dict(op=op)
        lse = op == "logsumexp"
        x = torch.randn((8192, 16384) if lse else (4096, 32768), device="cuda",
                        dtype=torch.float32 if lse else torch.float16)
        funcs = {"library": lambda: getattr(torch, op)(x, -1)}
        for version in VERSIONS:
            for case in (("frag2048", "layout") if lse else (op,)):
                path = FOLDER / version / f"{case}_80.cubin"
                binary = Loaded(path, info[version, case])
                arm = f"{version}_layout" if case == "layout" else version
                funcs[arm] = lambda kernel=binary: kernel(
                    x, x.new_empty(len(x)) if lse else torch.empty_like(x))
                run.write("image", case=case, arm=arm, sha=info[version, case]["cubin_sha"])
        collect(run, op, funcs, x.shape)
    # Keep all artifacts loaded for this process only.


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    a = cli.parse_args()
    with session(a.out / f"scan{a.run}.jsonl.gz", 57182+a.run,
                 ["version_test.py", "release_test.py", "releases.py", "lower.py",
                  "build_releases.sh", "layout.py"]) as r:
        measure(r, a)
