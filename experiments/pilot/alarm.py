"""Intervene on the input immediately preceding a scale-layout alert."""
import argparse
import gc
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .assets import ENTRIES, REV, ensure_swe
from .awq import METRICS
from .budget import DIRS
from .report import RESULTS, ratio, read, save

ENTRY = "pytorch_ao/2894/e0"
SEQUENCES = {"next": (4, 0), "insert": (4, 5, 0)}
SHAPES = {4: (16, 8192, 160), 0: (1, 8192, 160), 5: (1, 5120, 256)}


def worker(args):
    import torch
    from torch._dynamo.utils import get_compilation_metrics
    from torch._inductor.runtime.cache_dir_utils import cache_dir
    from triton import knobs

    from .common import load_py, session, sync_time
    from .external import WORKER_REV, harness, measure

    assert cache_dir() == os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert knobs.cache.dir == os.environ["TRITON_CACHE_DIR"]
    harness_utils = harness()
    directory = ENTRIES / ENTRY
    infra = load_py("task_infra", directory / "infra.py")
    source = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    seed = 3210100000 + 100000*args.run
    seq = SEQUENCES[args.order]
    files = ["alarm.py", "ALARM.md", "external.py", "EXTERNAL.md", "awq.py", "budget.py", "schedule.csv"]

    def metrics(start):
        return [{k: getattr(m, k) for k in METRICS} for m in get_compilation_metrics()[start:]]

    with session(args.out, seed, files) as run:
        run.tags = dict(entry=ENTRY, run=args.run, prefix=args.order)
        run.write("tasks", rev=REV, harness=WORKER_REV, sequence=seq)
        torch._dynamo.config.recompile_limit = 32
        funcs = dict(direct=source, target=target, compile=torch.compile(source))
        for idx in seq:
            case = infra.FULL_WORKLOADS[idx]
            assert (case.E, case.N, case.K) == SHAPES[idx]
            run.tags.update(index=idx, workload=case.name)
            case_seed = seed+idx*100
            run.rng.seed(case_seed)
            n = len(get_compilation_metrics())
            start = sync_time()
            measure(run, harness_utils, infra, case, funcs, case_seed)
            gc.collect()
            torch.cuda.empty_cache()
            run.write("cost", elapsed_s=sync_time()-start, metrics=metrics(n))

        # Identical extra data and order for both prefixes. Nothing follows capture.
        n = len(get_compilation_metrics())
        torch.manual_seed(seed+99)
        run.rng.seed(seed+99)
        x = infra.generate_inputs(infra.FULL_WORKLOADS[0], device="cuda")
        ref = source(**x)
        graphs = run.capture({k: (lambda f=f: f(**x)) for k, f in funcs.items()}, "swizzle")
        launch = {arm: g[0] for arm, g in graphs.items()}
        for prep, count in run.order([("evict", 1), ("repeat", 32)]):
            run.bench(launch, "swizzle", blocks=31, inner=count, prep=prep)
        exact = {k: torch.equal(out, ref) and out.dtype == ref.dtype for k, (_, out) in graphs.items()}
        run.write("replay", seed=seed+99, exact=exact, metrics=metrics(n))
        assert all(exact.values())


def launch(args):
    ensure_swe()
    sequence = list(SEQUENCES)
    if args.run == 1:
        sequence.reverse()
    for order in sequence:
        dest = args.out / f"ao_{order}{args.run}.jsonl.gz"
        if dest.exists():
            read(dest)
            continue
        with TemporaryDirectory(prefix="conversion-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            for i, name in enumerate(DIRS):
                sub = Path(tmp) / str(i)
                sub.mkdir()
                env[name] = str(sub)
            subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.alarm",
                            "--run", str(args.run), "--order", order, "--out", str(dest)],
                           env=env, check=True, timeout=900)
        print("finished", order, args.run, flush=True)


def tables(root):
    rows = []
    signatures = {}
    for order, seq in SEQUENCES.items():
        for trial in range(3):
            raw = read(root / f"ao_{order}{trial}.jsonl.gz")
            assert raw[1]["sequence"] == list(seq) and raw[1]["rev"] == REV
            assert raw[1]["harness"] == "347c8188ab124311ecf535f81c43a86533cde012"
            costs = {r["index"]: r for r in raw if r["kind"] == "cost"}
            repeated, = [r for r in raw if r["kind"] == "replay"]
            assert list(costs) == list(seq) and all(repeated["exact"].values())
            times = [r for r in raw if r["kind"] == "time"]
            assert len(times) == len(seq)+2
            for t in times:
                assert t["entry"] == ENTRY and t["prefix"] == order and t["run"] == trial
                idx = t["index"]
                if t["phase"] == "external":
                    mode, info, seed = "call", costs[idx], t["seed"]
                    assert seed == raw[0]["seed"]+idx*100
                    assert len(t["order"]) == 21 and all(t["valid"].values())
                    for checks in t["checks"].values():
                        assert len(checks) == 10 and all(r["passed"] for r in checks)
                else:
                    mode, info, seed = t["prep"], repeated, repeated["seed"]
                    assert seed == raw[0]["seed"]+99
                    assert idx == 0 and len(t["order"]) == 31 and t["inner"] == {"evict": 1, "repeat": 32}[mode]
                key, signature = (idx, trial, mode), (seed, t["order"])
                assert signatures.setdefault(key, signature) == signature
                graphs = [m for m in info["metrics"] if m["graph_input_count"] is not None]
                y = t["samples"]
                r, lo, hi = ratio(y["target"], y["compile"])
                rows.append(dict(prefix=order, run=trial, workload=t["workload"], index=idx, mode=mode,
                                 seed=seed, graphs=len(graphs), inputs=" ".join(str(m["graph_input_count"]) for m in graphs),
                                 **{arm+"_us": median(a) for arm, a in y.items()}, relative=r, lo=lo, hi=hi,
                                 alarm=r > 1.20, above=lo > 1.20, dev_pass=(r <= 1/1.10 if idx == 4 else None)))
    save(root / "ao_order.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--run", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--order", choices=SEQUENCES)
    opt = parser.parse_args()
    if opt.order:
        worker(opt)
    else:
        launch(opt)
