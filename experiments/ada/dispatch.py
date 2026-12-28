"""Reproducible four-board schedule for the original primary PRs and downstream experiments."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import fcntl
import gzip
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import sysconfig
import time

from experiments.merge.build import HERE, RESULTS
from experiments.merge.design import NEW, PRIOR, read
from .recovery import Stopped, quarantine, quarantine_clock, wait_for_board

REFERENCE = Path(__file__).resolve().parent / "reference"
FRAMES = {
    "A": ("cohort", "cohort", "", 9403),
    "B": ("history", "fg_bench", "preflight", 18251),
    "C": ("dispatch", "fi_bench", "check_dispatch", 5678),
    "D": ("lineage", "lineage_bench", "check_lineage", 78531),
    "E": ("native", "native_bench", "check_native", 19981),
    "F": ("replication", "replication_bench", "check_replication", 489714),
    "I": ("ggml", "ggml", "", 0),
    "J": ("ort", "ort", "", 0),
    "K": ("aten", "aten", "", 0),
    "L": ("lanes", "lanes", "", 0),
    "M": ("lm", "lm", "", 0),
}
OMIT = {("I", "18930"), ("B", "1174")}
BOARDS = (0, 1, 2, 3)


@dataclass(frozen=True)
class Task:
    series: str
    name: str
    stage: str
    output: Path
    command: tuple
    gate: Path | None = None
    tie: str = ""
    others: tuple = ()

    @property
    def key(self):
        return f"{self.series}/{self.name}"

    @property
    def panel(self):
        return self.tie or self.key

    @property
    def paths(self):
        return (self.output, *self.others)


def module(name, *args):
    return (sys.executable, "-u", "-m", "experiments.merge." + name, *map(str, args))


def primary():
    # Only source identities and A100 process durations inform the schedule.
    groups = defaultdict(dict)
    for row in read(REFERENCE / "workload_index.csv"):
        frame, key = row["frame"], row["identifier"]
        if (frame, key) in OMIT:
            continue
        if frame == "J":
            key = "ort"
        groups[frame][key] = "ort" if frame == "J" else row["url"]
    assert set(groups) == set(FRAMES) and set(map(int, groups["A"])) == set(NEW + PRIOR)
    for stage in ("probe", "0", "1", "2"):
        trial = 0 if stage == "probe" else int(stage)
        for frame, (arm, name, probe, seed) in FRAMES.items():
            ids = list(groups[frame])
            if stage == "probe" and not probe:
                continue
            if frame == "A" and trial == 0:
                ids = [str(i) for i in NEW + PRIOR if i not in (79, 105)]
                Random(seed).shuffle(ids)
                last = ["79", "105"]
                Random(seed).shuffle(last)
                ids.extend(last)
            elif seed:
                ids = list(map(str, NEW + PRIOR)) if frame == "A" else sorted(ids, key=int)
                Random(seed + trial).shuffle(ids)
            for key in ids:
                assert (frame, key) not in OMIT
                folder = probe if stage == "probe" else arm
                output = RESULTS / folder / f"{key}-{trial}.jsonl.gz"
                gate = RESULTS / probe / f"{key}-0.jsonl.gz" if probe and stage != "probe" else None
                if frame in "ABCDEF":
                    cmd = module(name, "--worker", key, "--run", trial, "--out", output)
                    if stage == "probe":
                        cmd += ("--probe",)
                else:
                    opts = [] if frame == "J" else ["--pr", key]
                    cmd = module(name, *opts, "--run", trial)
                yield Task(frame, key, stage, output, cmd, gate, groups[frame][key])


def panels():
    from experiments.merge.execute import ALL
    for trial in range(3):
        keys = list(ALL)
        Random(417349 + trial).shuffle(keys)
        for study, name in keys:
            output = RESULTS / study / f"{name}-{trial}.jsonl.gz"
            cmd = module("execute", "--study", study, "--only", name, "--run", trial)
            yield Task(study, name, str(trial), output, cmd)


def secondary():
    from experiments.merge.measure import jobs
    paused = {v["group"] for v in read(HERE / "a100_close.csv")}
    for job in jobs():
        if (not job.target or job.group in paused or job.module in {r[1] for r in FRAMES.values()}
                or job.group == "residency"):
            continue
        # Three runs of a panel share a board. Preserve one-off commands.
        name = job.target.split("/")[-1]
        label = "single"
        if "--run" in job.args:
            label = str(job.args[job.args.index("--run") + 1])
            name = name.removesuffix("-" + label)
        yield Task(job.group, name, label, job.path(), tuple(job.command()))


def occupancy():
    from .occupancy import DRY, GROUPS, NAME
    for trial in (3, 0, 1, 2):
        for name in GROUPS:
            dry = DRY / f"{name}-3.jsonl.gz"
            out = dry if trial == 3 else RESULTS / NAME / f"{name}-{trial}.jsonl.gz"
            cmd = (sys.executable, "-u", "-m", "experiments.ada.occupancy", "--group", name, "--run", str(trial))
            yield Task(NAME, name, "smoke" if trial == 3 else str(trial), out, cmd, None if trial == 3 else dry)


def fixtures():
    jobs = [q for q in primary() if q.series in ("K", "M")]
    for smoke in (True, False):
        for job in jobs:
            if smoke and job.stage != "0":
                continue
            group = job.output.parent.name
            label = group + "_fixed"
            dry = HERE / "attempts" / (label + "_preflight") / f"{job.name}-3.jsonl.gz"
            target = dry if smoke else RESULTS / label / job.output.name
            cmd = (sys.executable, "-u", "-m", "experiments.ada.fixture", "--group", group,
                   "--pr", job.name, "--run", job.stage)
            yield Task(label, job.name, "smoke" if smoke else job.stage, target,
                       cmd + (("--smoke",) if smoke else ()), None if smoke else dry, job.panel)


def supplements():
    """Remaining measured interventions with one process per record."""
    from experiments.merge.cross import jobs
    from experiments.merge.extras import JOBS
    for key, trial in jobs():
        output = RESULTS / "cross" / f"{key}-{trial}.jsonl.gz"
        yield Task("cross", key, str(trial), output,
                   module("cross", "--worker", "--only", key, "--run", trial))
    for trial in range(3):
        choices = [(k, n) for k in JOBS if k != "split" for n in JOBS[k]]
        Random(198630 + trial).shuffle(choices)
        choices.extend(("split", n) for n in JOBS["split"])
        for k, n in choices:
            output = RESULTS / k / f"{n}-{trial}.jsonl.gz"
            yield Task(k, n, str(trial), output, module("extras", "--study", k, "--only", n, "--run", trial))


def suites():
    """Keep each original suite's smoke and timing commands on the same GPU."""
    from experiments.merge.author_order_design import FRAME, jobs
    from experiments.merge.neighbors_suite import SMOKE
    from experiments.merge.author_orders import location
    # The author-order trial requires the corresponding neighbors preflight.
    for trial in (3, 0, 1, 2):
        stage = "smoke" if trial == 3 else str(trial)
        opts = ["--smoke"] if trial == 3 else ["--run", trial]
        order = list(FRAME)
        Random(501185 + trial * 1102).shuffle(order)
        for pr in order:
            out = (SMOKE if trial == 3 else RESULTS / "neighbors") / f"{pr}-{trial}.jsonl.gz"
            yield Task("neighbors", str(pr), stage, out, module("neighbors_suite", "--pr", pr, *opts))
    for trial in range(3):
        for pr, rule in jobs(trial):
            out = location(RESULTS / "author_orders", pr, trial, rule)
            cmd = module("author_orders", "--pr", pr, "--rule", rule, "--run", trial)
            yield Task("author_orders", f"{pr}-{rule}", str(trial), out, cmd, tie=f"neighbors/{pr}")
    recorded = read(REFERENCE / "inventory.csv")
    for study in ("mapping", "bags", "segments", "light", "greedy", "coat", "forward_clock"):
        controller = "clock" if study == "forward_clock" else study
        names = [r["job"][:-2] for r in recorded if r["arm"] == study and r["job"].endswith("-0")]
        assert names and len(names) * 3 == sum(r["arm"] == study for r in recorded)
        for smoke in (True, False):
            folder = HERE / "attempts" / (controller + "_preflight") if smoke else RESULTS / study
            outputs = [folder / f"{n}-{t}.jsonl.gz" for t in ((3,) if smoke else range(3)) for n in names]
            cmd = module(controller + "_suite", *(["--smoke"] if smoke else []))
            yield Task(study, "suite", "smoke" if smoke else "time", outputs[0], cmd, others=tuple(outputs[1:]))


def assign(tasks):
    weight = {(r["arm"], r["job"]): float(r["duration_s"]) for r in read(REFERENCE / "inventory.csv")}
    costs = defaultdict(float)
    for task in tasks:
        for path in task.paths:
            costs[task.panel] += 4 + weight.get((path.parent.name, path.name.removesuffix(".jsonl.gz")), 15)
    location = {}
    seconds = dict.fromkeys(BOARDS, 0.)
    for panel in sorted(costs, key=lambda k: (-costs[k], k)):
        gpu = min(BOARDS, key=seconds.get)
        location[panel] = gpu
        seconds[gpu] += costs[panel]
    return location


def check(path, gpu):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        env = json.loads(next(stream))
        last = env
        for line in stream:
            last = json.loads(line)
    if env["kind"] != "env" or last["kind"] != "done" or env["board"]["index"] != gpu:
        raise ValueError(f"Incomplete or mismatched record {path}")
    root = Path(os.environ["ADA_ROOT"])
    monitor = root / env["board"]["monitor"]
    status = json.loads(monitor.with_suffix(".json").read_text())
    assert status["status"] == 0 and status["uuid"] == env["board"]["uuid"]


def warper_inputs(models):
    """Check every prefix against the frozen document manifest before allocating a GPU."""
    from experiments.merge.warper_design import KEYS, LENGTH, REPS, TOKENS, records, token_hash
    assert set(models) <= set(KEYS)
    for key in sorted(models):
        path = TOKENS / f"{key}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run python -m experiments.merge.warper_assets in the staged tree")
        data = json.loads(path.read_text())
        expected = {(r, int(v["group"]), int(v["slot"])): v["tokens"] for r in range(4) for v in records(key, r)}
        assert len(expected) == len(data) == REPS * 8
        for v in data:
            assert len(v["ids"]) == LENGTH
            assert expected.pop((v["run"], v["group"], v["slot"])) == token_hash(v["ids"])
        assert not expected


def native_libraries(panel, env):
    """Let standalone ggml and CUB executables use the pinned CUDA wheels.

    Python extensions already see these via their runpaths. The executables
    launch in fresh address spaces without PyTorch's loaded libraries.
    """
    if panel in ("topk/test", "topk/perf", "submit/sub"):
        libraries = (("cuda_runtime", "libcudart.so.12"), ("cublas", "libcublas.so.12"),
                     ("cublas", "libcublasLt.so.12"))
    elif panel in ("radix/functional", "scaled/tests"):
        libraries = (("cuda_nvrtc", "libnvrtc.so.12"), ("curand", "libcurand.so.10"))
    else:
        return
    base = Path(sysconfig.get_path("purelib")) / "nvidia"
    paths = []
    for package, library in libraries:
        directory = base / package / "lib"
        if not (directory / library).is_file():
            raise FileNotFoundError(directory / library)
        if str(directory) not in paths:
            paths.append(str(directory))
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)


def launch(job, gpu, folder):
    existing = [p for p in job.paths if p.exists()]
    for path in existing:
        check(path, gpu)
    if len(existing) == len(job.paths):
        return "retained"
    if job.key == "ci/ids" or job.series == "nms_offset":
        # A missing prerequisite must not leave a half-written CUDA log.
        from .audit import first
        from .nms import sources
        inputs = (sources(job.name) if job.series == "nms_offset" else
                  [Path("ci_router") / f"router-{r}.jsonl.gz" for r in range(3)])
        for path in inputs:
            source = RESULTS / path
            check(source, first(source)["board"]["index"])
    cmd = job.command
    if job.gate is not None:
        check(job.gate, gpu)
        if job.series in "BDF":
            from experiments.merge.fg_bench import probe_status
            usable = probe_status(job.gate.parent, int(job.name))
            if not usable:
                return "no_valid_probe"
            cmd += ("--cases", *map(str, usable))
    job.output.parent.mkdir(exist_ok=True, parents=True)
    cores = ",".join(str(2 * gpu + i) for i in (0, 1, 16, 17))
    path = folder / (job.output.name.removesuffix(".jsonl.gz") + f"-{time.time_ns()}.log")
    arg = ("taskset", "-c", cores, sys.executable, "-m", "experiments.ada.guard", str(gpu), *cmd)
    print(f"GPU {gpu} {job.key} {job.stage} {path}", flush=True)
    env = os.environ.copy()
    native_libraries(job.key, env)
    extra = {"vmoba": "wan", "snap": "pyg", "gat": "pyg"}.get(cmd[3].split(".")[-1])
    if extra:
        env["PYTHONPATH"] = os.pathsep.join([str(Path(env["MERGE_DATA"]) / extra), env["PYTHONPATH"]])
    with path.open("x") as output:
        def invoke():
            wait_for_board(gpu)
            return subprocess.run(arg, stdout=output, stderr=subprocess.STDOUT, env=env).returncode
        if job.series == "A":
            # Several boards replay the same extraction. Entry 106, for
            # example, rewrites a header before PyTorch takes its build lock.
            # Serialize only like entries, outside the monitored interval.
            with (folder.parent / f"cohort-{int(job.name)}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                rc = invoke()
        else:
            rc = invoke()
    if rc:
        if quarantine(Path(os.environ["ADA_ROOT"]).resolve(), job, gpu, path):
            raise Stopped(f"Guard stopped {job.key} in {path}")
        raise RuntimeError(f"Exit {rc} in {path}")
    for item in job.paths:
        check(item, gpu)
    if quarantine_clock(Path(os.environ["ADA_ROOT"]).resolve(), job, gpu, path):
        raise Stopped(f"Internal clock excursion for {job.key} in {path}")
    return "done"


def worker(gpu, jobs):
    root = Path(os.environ["ADA_ROOT"]).resolve()
    if HERE.resolve() != root / "source/experiments/merge" or "experiments.ada.guard" not in (HERE / "locked.sh").read_text():
        raise ValueError("Use the staged copy under ADA_ROOT/source")
    folder = root / "runs" / f"gpu{gpu}"
    folder.mkdir(exist_ok=True, parents=True)
    failures = 0
    for job in jobs:
        rec = dict(gpu=gpu, panel=job.key, stage=job.stage, start=time.time_ns(),
                   path=str(job.output.relative_to(root)), command=list(job.command))
        try:
            for attempt in range(3):
                try:
                    rec["result"] = launch(job, gpu, folder)
                    break
                except Stopped:
                    if attempt == 2:
                        raise
                    # Give the previous CUDA process time to leave NVML.
                    time.sleep(2)
                    rec["retries"] = attempt + 1
        except (Exception, EOFError) as exc:
            rec["result"] = "error"
            rec["error"] = repr(exc)
            failures += 1
            print("ERROR", gpu, job.key, job.stage, exc, flush=True)
        rec["end"] = time.time_ns()
        with (folder / "attempts.jsonl").open("a") as log:
            print(json.dumps(rec), file=log)
    return failures


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    groups = dict(primary=primary, panels=panels, secondary=secondary, supplements=supplements,
                  suites=suites, occupancy=occupancy, fixtures=fixtures)
    cli.add_argument("set", choices=groups)
    cli.add_argument("--series", nargs="+")
    cli.add_argument("--only", nargs="+", help="Specific series/name keys")
    cli.add_argument("--stage", nargs="+")
    cli.add_argument("--defer-router-audit", action="store_true",
                     help="Leave ci/ids to the cross-board barrier in ada.replay")
    cli.add_argument("--gpu", nargs="+", type=int, choices=BOARDS, default=BOARDS)
    cli.add_argument("--run", action="store_true", help="Default prints the plan")
    opt = cli.parse_args()
    tasks = list(groups[opt.set]())
    assert sum(len(t.paths) for t in tasks) == len({path for t in tasks for path in t.paths})
    for selection, keys in ((opt.series, {t.series for t in tasks}), (opt.only, {t.key for t in tasks}),
                            (opt.stage, {t.stage for t in tasks})):
        if selection and set(selection) - keys:
            cli.error(f"Unknown selectors {set(selection) - keys}")
    # Repeated K/M measurements must stay on the board used in the main trial.
    place = assign(list(primary()) if opt.set == "fixtures" else tasks)
    by_gpu = defaultdict(list)
    for task in tasks:
        gpu = place[task.panel]
        if ((not opt.only or task.key in opt.only) and gpu in opt.gpu
                and (not opt.stage or task.stage in opt.stage) and (not opt.series or task.series in opt.series)):
            by_gpu[gpu].append(task)
    if not by_gpu:
        cli.error("Empty selection")
    if opt.run and (models := {t.name for jobs in by_gpu.values() for t in jobs if t.series == "warper"}):
        warper_inputs(models)
    if not opt.run:
        writer = csv.writer(sys.stdout)
        writer.writerow(("gpu", "series", "name", "stage", "target"))
        for gpu, jobs in sorted(by_gpu.items()):
            for job in jobs:
                for path in job.paths:
                    dest = path.relative_to(RESULTS) if path.is_relative_to(RESULTS) else path.relative_to(HERE)
                    writer.writerow((gpu, job.series, job.name, job.stage, dest))
        return
    if not __debug__:
        cli.error("Run with assertions enabled")
    full = [(gpu, job) for gpu, jobs in by_gpu.items() for job in jobs if job.series == "bias_full"]
    for gpu, job in full:
        by_gpu[gpu].remove(job)
    audits = [(gpu, job) for gpu, jobs in by_gpu.items() for job in jobs if job.key == "ci/ids"]
    for gpu, job in audits:
        by_gpu[gpu].remove(job)
    # Offset replays can consume detections generated on a different board.
    offsets = [(gpu, job) for gpu, jobs in by_gpu.items() for job in jobs if job.series == "nms_offset"]
    for gpu, job in offsets:
        by_gpu[gpu].remove(job)
    with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
        work = [pool.submit(worker, gpu, jobs) for gpu, jobs in by_gpu.items()]
        failures = sum(f.result() for f in work)
    if not opt.defer_router_audit:
        failures += sum(worker(gpu, [job]) for gpu, job in audits)
    if offsets:
        with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
            work = [pool.submit(worker, gpu, [job for board, job in offsets if gpu == board])
                    for gpu in by_gpu if any(board == gpu for board, _ in offsets)]
            failures += sum(f.result() for f in work)
    if full:
        from .bias import freeze
        freeze(Path(os.environ["ADA_ROOT"]).resolve())
        with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
            work = [pool.submit(worker, gpu, [job for board, job in full if gpu == board])
                    for gpu in by_gpu if any(board == gpu for board, _ in full)]
            failures += sum(f.result() for f in work)
    if failures:
        raise SystemExit(f"{failures} failed tasks. Review the per-GPU logs before resuming.")


if __name__ == "__main__":
    main()
