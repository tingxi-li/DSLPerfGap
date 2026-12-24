"""Change only the input seed sequence on the static speculative sampling test."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._dynamo.utils import get_compilation_metrics, set_compilation_metrics_limit

from .assets import ENTRIES, REV, ensure_swe
from .awq import METRICS
from .common import RESULTS, load_py, session, sync_time
from .external import WORKER_REV, harness, measure
from .report import read

ENTRY = "vllm-project_vllm/14930/e1"


def test(args):
    ensure_swe()
    util = harness()
    directory = ENTRIES / ENTRY
    infra = load_py("task_infra", directory / "infra.py")
    direct = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    original = read(args.out / "fixed" / f"fixed-14930-{args.run}.jsonl.gz")
    dev = next(r for r in original if r["kind"] == "time")
    idx = dev["index"]
    workload = infra.FULL_WORKLOADS[idx]
    assert workload.name == dev["workload"] == "bs256_k3_mid_mismatch" and dev["entry"] == ENTRY
    files = ["REPEAT.md", "repeated.py", "fixed.py", "external.py", "awq.py", "EXTERNAL.md", "matrix.csv"]
    out = args.out / f"tokens_{args.mode}{args.run}.jsonl.gz"
    with session(out, original[0]["seed"], files) as run:
        run.tags = dict(entry=ENTRY, run=args.run, index=idx, workload=workload.name, mode=args.mode)
        run.write("tasks", rev=REV, harness=WORKER_REV, dynamic=False)
        run.order(range(5))  # Reproduce the original shuffle of the five other tests.
        torch._dynamo.config.recompile_limit = 32
        set_compilation_metrics_limit(1024)
        funcs = dict(direct=direct, target=target, compile=torch.compile(direct, dynamic=False))
        seen = []
        start = sync_time()

        def generate(w, device):
            seed = dev["seed"] + (len(seen) if args.mode == "vary" else 0)
            torch.manual_seed(seed)
            inputs = infra.generate_inputs(w, device=device)
            ids = [v for group in inputs["draft_token_ids_list"] for v in group]
            seen.append((seed, ids, len(get_compilation_metrics())))
            return inputs

        measure(run, util, SimpleNamespace(generate_inputs=generate), workload, funcs, dev["seed"])
        elapsed = sync_time()-start
        metrics = get_compilation_metrics()
        assert len(seen) == 24 and len(metrics) < 1024
        stops = [n for _, _, n in seen[1:]] + [len(metrics)]
        for j, ((seed, ids, k), end) in enumerate(zip(seen, stops, strict=True)):
            events = [{key: getattr(m, key) for key in METRICS} for m in metrics[k:end]]
            run.write("call", call=j, input_seed=seed, ids=ids, metrics=events)
        run.write("cost", elapsed_s=elapsed, allocated=torch.cuda.max_memory_allocated())
        print(args.run, args.mode, round(elapsed, 3), "s", len(metrics), "metrics", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--run", required=True, type=int, choices=(0, 1, 2))
    p.add_argument("--mode", required=True, choices=("repeat", "vary"))
    test(p.parse_args())
