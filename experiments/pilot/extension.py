"""Additional released workloads and the ten PRs with short workload lists."""
import argparse
from collections import defaultdict
import csv
import gc
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from .assets import ENTRIES, REV, ensure_swe
from .common import HERE, RESULTS, load_py, session, sync_time
from .external import harness, message, measure, WORKER_REV
from .sample import geometry


def scale(pr, w):
    """Use equivalent proxies for the ten PRs not in the original mapping."""
    if pr == 2864:
        return w.num_groups*w.hidden*w.split_alignment
    if pr == 21387:
        return max(1, w.bsz)*w.num_tokens*w.num_heads*w.head_size
    if pr == 23938:
        return math.prod(w.shape)
    if pr == 24728:
        return w.num_tokens*w.num_routed_experts
    if pr == 24732:
        return w.batch*w.seq_len*w.num_heads*w.head_dim
    if pr == 26733:
        return w.num_tokens*w.hidden_size
    if pr == 21229:
        return w.num_tokens*w.top_k_num*w.max_lora_rank*(w.K+w.N)
    if pr == 34854:
        return w.batch_size*w.vocab_size
    if pr == 36596:
        return w.B*w.HV*w.K*w.V
    if pr == 39458:
        return len(w.seq_lens)*w.max_decode_len*(w.max_num_blocks_per_req or max(w.seq_lens))
    return math.prod(geometry(pr, w))


def generate():
    ensure_swe()
    primary = defaultdict(list)
    with (HERE / "matrix.csv").open() as f:
        for r in csv.DictReader(f):
            primary[r["entry"]].append(int(r["index"]))
    tasks = []
    with (HERE / "exclusions.csv").open() as f:
        for r in csv.DictReader(f):
            entry = r["entry"]
            pr = int(entry.split("/")[1])
            if r["decision"] == "included" and pr not in (12642, 14869):
                group = "omitted"
            elif r["decision"] == "fewer than six workloads":
                group = "short"
            else:
                continue
            work = load_py("extend_"+str(pr), ENTRIES / entry / "infra.py").FULL_WORKLOADS
            indices = [i for i in range(len(work)) if i not in primary[entry]]
            if not indices:
                continue
            dev = primary[entry][0] if group == "omitted" else max(indices, key=lambda i: scale(pr, work[i]))
            for i in [dev, *(i for i in indices if i != dev)]:
                tasks.append(dict(entry=entry, source=r["source"], group=group, index=i,
                                  name=work[i].name, development=i == dev,
                                  scale=scale(pr, work[i]), released=len(work)))
    assert len(tasks) == 265 and len({r["entry"] for r in tasks}) == 40
    with (HERE / "extension.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
    print(len(tasks), "per round")


def worker(args, cases):
    entry = args.worker
    util = harness()
    directory = ENTRIES / entry
    infra = load_py("task_infra", directory / "infra.py")
    source = load_py("task_source", directory / "source.py").source_impl
    target = load_py("task_target", directory / "target.py").optimized_impl
    seed = 170000001 + 500000000*args.run + int(entry.split("/")[1])*10000
    files = ["external.py", "EXTERNAL.md", "matrix.csv", "sample.py",
             "extension.py", "extension.csv", "EXTENSION.md", "exclusions.csv"]
    with session(args.out, seed, files) as run:
        run.tags = dict(entry=entry, run=args.run, group=cases[0]["group"])
        run.write("tasks", rev=REV, harness=WORKER_REV)
        torch._dynamo.config.recompile_limit = 64
        functions = dict(direct=source, target=target)
        if cases[0]["source"] == "pytorch":
            functions["compile"] = torch.compile(source)
        for case in [cases[0], *run.order(cases[1:])]:
            idx = int(case["index"])
            w = infra.FULL_WORKLOADS[idx]
            assert w.name == case["name"]
            run.tags.update(index=idx, workload=w.name)
            print(entry, args.run, w.name, flush=True)
            start = sync_time()
            try:
                measure(run, util, infra, w, functions, seed + 100*idx)
            except Exception as exc:
                print(message(exc), flush=True)
                run.write("failed", error=message(exc))
            run.write("cost", elapsed_s=sync_time()-start, allocated=torch.cuda.max_memory_allocated())
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def main(args):
    if args.generate:
        return generate()
    matrix = defaultdict(list)
    with (HERE / "extension.csv").open() as f:
        for row in csv.DictReader(f):
            matrix[row["entry"]].append(row)
    if args.worker:
        return worker(args, matrix[args.worker])
    ensure_swe()
    harness()
    args.out.mkdir(exist_ok=True, parents=True)
    for entry in matrix:
        pr = entry.split("/")[1]
        dest = args.out / f"add-{pr}-{args.run}.jsonl.gz"
        if dest.exists():
            with gzip.open(dest, "rt") as f:
                if json.loads(list(f)[-1])["kind"] == "done":
                    continue
            raise RuntimeError(f"Incomplete run {dest}")
        subprocess.run([sys.executable, "-u", "-m", "experiments.pilot.extension",
                        "--worker", entry, "--run", str(args.run), "--out", dest], check=True, timeout=1800)
        print("finished", entry, args.run, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--out", type=Path, default=RESULTS / "extension")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--worker")
    main(p.parse_args())
