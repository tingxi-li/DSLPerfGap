"""Check two full, ragged padding outputs without materializing full error tensors."""
import argparse
import gc
from pathlib import Path

import torch

from .assets import ENTRIES, REV, ensure_swe
from .common import RESULTS, load_py, session, sync_time
from .external import WORKER_REV, harness, measure, message
from .schedule import HERE, read_rows

ENTRY = "flashinfer-ai_flashinfer/1025/e0"
CASE = "bs47_len8011_d4096"
ROWS = 8192


class SlicedCheck:
    def __init__(self, util):
        self.original = util
        self.clone_args = util.clone_args
        self.invoke = util.invoke

    def check_correctness(self, source, target, **options):
        assert len(source) == len(target) == 2
        assert not self.original._shares_memory(source, target)
        assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(source, target, strict=True))
        checked = 0
        exact = passed = True
        maximum = 0.
        for a, b in zip(source, target, strict=True):
            for begin in range(0, len(a), ROWS):
                x, y = a[begin:begin+ROWS], b[begin:begin+ROWS]
                ok = self.original.check_correctness(x, y, **options)
                passed &= bool(ok["passed"])
                exact &= torch.equal(x, y)
                checked += x.numel()
                maximum = max(maximum, ok["max_abs_error"])
        assert checked == sum(t.numel() for t in source)
        return dict(passed=passed and exact, upstream=passed, exact=exact, checked=checked,
                    max_abs_error=maximum, shapes=[list(x.shape) for x in source])


def main(args):
    ensure_swe()
    util = SlicedCheck(harness())
    directory = ENTRIES / ENTRY
    infra = load_py("task_infra", directory / "infra.py")
    direct = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    cases = [r for r in read_rows(HERE / "extension.csv") if r["entry"] == ENTRY
             and (r["development"] == "True" or r["name"] == CASE)]
    assert len(cases) == 2 and cases[1]["name"] == CASE
    seed = 3172500000 + args.run*100000
    files = ["pad_probe.py", "PADDING.md", "EXTERNAL.md", "external.py", "extension.csv", "schedule.py"]
    with session(args.out / f"pad_probe{args.run}.jsonl.gz", seed, files) as run:
        run.tags = dict(entry=ENTRY, run=args.run)
        run.write("tasks", rev=REV, harness=WORKER_REV, rows=ROWS)
        torch._dynamo.config.recompile_limit = 64
        funcs = dict(direct=direct, target=target, compile=torch.compile(direct))
        for r in cases:
            idx = int(r["index"])
            w = infra.FULL_WORKLOADS[idx]
            assert w.name == r["name"]
            run.tags.update(index=idx, workload=w.name)
            print(args.run, w.name, flush=True)
            start = sync_time()
            try:
                measure(run, util, infra, w, funcs, seed+100*idx)
            except Exception as err:
                print(message(err))
                run.write("failed", error=message(err))
            run.write("cost", elapsed_s=sync_time()-start, allocated=torch.cuda.max_memory_allocated())
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--run", type=int, choices=(0, 1, 2), required=True)
    main(parser.parse_args())
