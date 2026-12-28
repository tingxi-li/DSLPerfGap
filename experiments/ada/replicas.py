"""Replay every primary PR on each additional physical card. Keep the original slot intact."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path
import os
import sys

from .dispatch import assign, BOARDS, primary, RESULTS, worker


def plan(gpu, root):
    tasks = list(primary())
    location = assign(tasks)
    dest = root / "replicas" / f"gpu{gpu}"
    for job in tasks:
        if location[job.panel] == gpu:
            continue
        target = dest / job.output.relative_to(RESULTS)
        guard = dest / job.gate.relative_to(RESULTS) if job.gate else None
        cmd = list(job.command)
        if "--out" in cmd:
            i = cmd.index("--out") + 1
            assert Path(cmd[i]) == job.output
            cmd[i] = str(target)
        else:
            cmd.extend(("--out", str(target.parent)))
        yield replace(job, output=target, gate=guard, command=tuple(cmd))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, nargs="+", choices=BOARDS, default=BOARDS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--series", nargs="+")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--stage", nargs="+", choices=("probe", "0", "1", "2"),
                        help="Run selected rounds in schedule order. Timings still require this board's own probes.")
    args = parser.parse_args()
    root = Path(os.environ["ADA_ROOT"]).resolve()
    if not __debug__ or Path.cwd().resolve() != root / "source" or len(set(args.gpu)) != len(args.gpu):
        parser.error("Use a unique GPU list, enable assertions and run from ADA_ROOT/source")
    jobs = {g: [job for job in plan(g, root) if (not args.series or job.series in args.series)
                and (not args.stage or job.stage in args.stage)
                and (not args.only or job.key in args.only)] for g in args.gpu}
    if not any(jobs.values()):
        parser.error("Empty selection")
    if not args.run:
        out = csv.writer(sys.stdout)
        out.writerow(("gpu", "series", "name", "stage", "target"))
        for g, tasks in jobs.items():
            for q in tasks:
                out.writerow((g, q.series, q.name, q.stage, q.output.relative_to(root)))
    else:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            work = [pool.submit(worker, g, tasks) for g, tasks in jobs.items()]
            failures = sum(t.result() for t in work)
        if failures:
            raise SystemExit(f"{failures} replay jobs failed")
