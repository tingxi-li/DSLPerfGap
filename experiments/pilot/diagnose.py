"""Reproduce one excluded task's error and the LayerNorm baseline effect separately."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .assets import ENTRIES, REV, ensure_swe
from .common import RESULTS, session, load_py, HERE
from .external import WORKER_REV, harness, clean


def chain(err):
    seen = set()
    result = []
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        text = " ".join(str(err).split())
        result.append([type(err).__name__, text[-160:]])
        err = err.__cause__ or err.__context__
    return result


def padding(run, util):
    entry = "NVIDIA_TensorRT-LLM/12642/e0"
    root = ENTRIES / entry
    infra = load_py("decode_infra", root / "infra.py")
    source = load_py("decode_ref", root / "source.py").source_impl
    target = load_py("decode_triton", root / "target.py").optimized_impl
    with TemporaryDirectory() as directory:
        # Original code already masks padded heads. Change just the lower
        # bound on that dimension, without writing into the benchmark tree.
        text = (root / "target.py").read_text()
        marker = "    max_pages = kv_indices.shape[0]"
        assert text.count(marker) == 1
        path = Path(directory) / "padded.py"
        path.write_text(text.replace(marker, "    head_ratio_padded = max(16, head_ratio_padded)\n" + marker))
        padded = load_py("decode_padded", path).optimized_impl
        for w in infra.FULL_WORKLOADS:
            x = infra.generate_inputs(w, device="cuda")
            try:
                target(**util.clone_args(x))
                torch.cuda.synchronize()
                error = []
            except Exception as exc:
                error = chain(exc)
            y = source(**util.clone_args(x))
            result = padded(**x)
            check = util.check_correctness(y, result, tolerance_from_reference_only=False)
            run.write("pad", entry=entry, workload=w.name, heads=w.n_heads // w.n_kv_heads,
                      error=error, **clean(check))
            print(w.name, error, check, flush=True)


def layernorm(run, util, trial):
    entry = "linkedin_Liger-Kernel/169/e0"
    root = ENTRIES / entry
    infra = load_py("layer_infra", root / "infra.py")
    source = load_py("layer_ref", root / "source.py").source_impl
    target = load_py("layer_target", root / "target.py").optimized_impl
    methods = dict(direct=source, target=target, compile=torch.compile(source))
    with (HERE / "matrix.csv").open() as f:
        workloads = [infra.FULL_WORKLOADS[int(r["index"])] for r in csv.DictReader(f) if r["entry"] == entry]
    torch._dynamo.config.recompile_limit = 32
    for w in [workloads[0], *run.order(workloads[1:])]:
        run.tags = dict(entry=entry, workload=w.name, m=w.M, n=w.N)
        torch.manual_seed(510000 + 100*trial + workloads.index(w))
        x = infra.generate_inputs(w, device="cuda")
        jobs = {k: lambda f=f: f(**x) for k, f in methods.items()}
        graphs = run.capture(jobs, "layer")
        for fn, _ in graphs.values():
            fn()
        for arm in ("target", "compile"):
            record = util.check_correctness(graphs["direct"][1], graphs[arm][1],
                                            tolerance_from_reference_only=False)
            run.write("check", arm=arm, **clean(record))
        for prep in run.order(["repeat", "evict"]):
            run.bench({a: g[0] for a, g in graphs.items()}, "layer", blocks=31, prep=prep)
        print(w.name, "complete", flush=True)


def main(args):
    ensure_swe()
    util = harness()
    with session(args.out / f"diagnose{args.run}.jsonl.gz", 111796 + args.run,
                 ["diagnose.py", "external.py", "matrix.csv"]) as run:
        run.write("followup", external=REV, harness=WORKER_REV)
        padding(run, util)
        layernorm(run, util, args.run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--run", type=int, required=True)
    main(cli.parse_args())
