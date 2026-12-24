"""Isolate the loop and block-size interaction in the selected GroupNorm pair."""
import argparse
import gc
import hashlib
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import FunctionType

import torch

from .assets import ENTRIES, REV, digest, ensure_swe
from .common import RESULTS, load_py, session
from .external import clean, harness, WORKER_REV

ENTRY = "linkedin_Liger-Kernel/1112/e0"
WHERE = ENTRIES / ENTRY
LENGTHS = (512, 1024, 2048, 2049, 3072, 4096, 4097, 6144, 8192, 8193, 12288, 16384)
SLOW = (16, 48, 12, 8192)
DEV = (128, 2048, 512, 512)


def operators():
    src = load_py("gn_old", WHERE / "source.py")
    dst = load_py("gn_new", WHERE / "target.py")
    return dict(source=src.source_impl, target=dst.optimized_impl)


def specialized(directory):
    """Keep upstream license and code local. Change just two argument annotations."""
    text = (WHERE / "target.py").read_text()
    for param in ("hidden_size", "channels_per_group"):
        position = f"    {param},  #"
        assert text.count(position) == 1
        text = text.replace(position, f"    {param}: tl.constexpr,  #")
    path = Path(directory) / "gn_special.py"
    path.write_text(text)
    return load_py("gn_special", path).optimized_impl


class InspectLaunch:
    """Capture actual launcher metadata once, outside measurement."""
    def __init__(self, kernel, warps):
        self.kernel = kernel
        self.warps = warps
        self.stats = None

    def __getitem__(self, grid):
        def dispatch(*args, **kw):
            if self.warps:
                kw["num_warps"] = self.warps
            compiled = self.kernel[grid](*args, **kw)
            if self.stats is None:
                self.stats = dict(block=kw["BLOCK_SIZE"], warps=compiled.metadata.num_warps,
                                  registers=compiled.n_regs, spills=compiled.n_spills,
                                  shared=compiled.metadata.shared,
                                  cubin=hashlib.sha256(compiled.asm["cubin"]).hexdigest())
            return compiled
        return dispatch


def instrument(fn, cap=None, warps=None):
    namespace = fn.__globals__.copy()
    name = "_group_norm_forward_kernel"
    observer = InspectLaunch(namespace[name], warps)
    namespace[name] = observer
    if cap:
        namespace["MAX_FUSED_SIZE"] = cap
    return FunctionType(fn.__code__, namespace), observer


def variants(ops, shape):
    for arm, fn in ops.items():
        if arm == "static" and shape != SLOW:
            continue
        yield arm, instrument(fn)
        if arm == "static":
            continue
        if shape == SLOW:
            for cap in (512, 1024, 2048, 4096, 8192, 16384):
                yield f"{arm}_cap{cap}", instrument(fn, cap)
            yield arm + "_8w", instrument(fn, warps=8)
            yield arm + "_16w", instrument(fn, warps=16)
        elif shape[3] > 2048 and shape[0] == 16:
            yield arm + "_cap8192", instrument(fn, 8192)


def measure(run, ops, util, infra, shape, seed):
    b, c, g, h = shape
    run.tags = dict(batch=b, channels=c, groups=g, length=h, elements=c*h//g, seed=seed)
    torch.manual_seed(seed)
    workload = infra.Workload("diagnostic", b, c, g, h)
    x = infra.generate_inputs(workload, device="cuda")
    jobs = dict(variants(ops, shape))
    functions = {k: lambda f=f: f(**x) for k, (f, _) in jobs.items()}
    graphs = run.capture(functions, "isolated", warm=2)
    for replay, _ in graphs.values():
        replay()
    source = graphs["source"][1]
    for name, (_, out) in graphs.items():
        result = util.check_correctness(source, out, tolerance_from_reference_only=False)
        exact = [torch.equal(a, b) for a, b in zip(source, out, strict=True)]
        run.write("check", arm=name, exact=exact, **clean(result), **jobs[name][1].stats)
    for prep in run.order(["evict", "repeat"]):
        time = run.bench({k: v[0] for k, v in graphs.items()}, "isolated", blocks=31, prep=prep)
        print(shape, prep, {k: round(median(t), 2) for k, t in time.items()}, flush=True)


@torch.inference_mode()
def main(args):
    ensure_swe()
    util = harness()
    infra = load_py("group_infra", WHERE / "infra.py")
    cases = [DEV] + [(16, 48, 12, h) for h in LENGTHS] + [(b, 48, 12, 8192) for b in (1, 4, 64)]
    files = ["group_norm.py", "GROUPNORM.md", "external.py"]
    seed = 729900 + 100*args.run
    with TemporaryDirectory() as directory, session(
            args.out / f"group{args.run}.jsonl.gz", seed, files) as run:
        ops = dict(**operators(), static=specialized(directory))
        run.write("pair", external=REV, harness=WORKER_REV, entry=ENTRY, smoke=args.smoke,
                  files={name: digest(WHERE / name) for name in ("infra.py", "source.py", "target.py")})
        for shape in ([SLOW] if args.smoke else run.order(cases)):
            measure(run, ops, util, infra, shape, seed+cases.index(shape))
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=int, required=True)
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
