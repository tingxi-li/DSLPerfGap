"""Drive the seven measurement queues, retaining each board's original workload order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from .archive import SCHEDULES

# Start the controls needed by the paired reports first. Keep each three-process
# series and its preflight intact. The dispatcher does the actual board assignment.
FIRST = """probe ci binding transport ggml framework flash_tiles zoo guard gat backend mix
           mix_decode score_path score_fp snap flat soft joint""".split()
PHASES = ("primary", "models", "controls")


def prepare(root):
    plans = {}
    for group in SCHEDULES:
        data = subprocess.check_output([sys.executable, "-m", "experiments.ada.dispatch", group])
        path = root / f"{group}.csv"
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Existing assignments differ in {path}")
        else:
            path.write_bytes(data)
        plans[group] = list(csv.DictReader(io.StringIO(data.decode())))
    return plans


def batches(plans, gpu, phases):
    def series(group):
        return list(dict.fromkeys(q["series"] for q in plans[group] if int(q["gpu"]) == gpu))
    if "primary" in phases:
        for frames in ("BCDFJKLM", "EI", "A"):
            keys = [s for s in frames if s in series("primary")]
            if keys:
                yield "primary" + frames, "primary", "--series", *keys
            if (frames == "BCDFJKLM" and gpu) or (frames == "A" and not gpu):
                yield "capacity", None
    if "models" in phases:
        yield "models", "panels"
        yield "supplements", "supplements"
    if "controls" in phases:
        if series("fixtures"):
            yield "fixture-smoke", "fixtures", "--stage", "smoke"
        yield "occupancy", "occupancy"
        if series("fixtures"):
            yield "fixture-time", "fixtures", "--stage", "0", "1", "2"
        available = series("secondary")
        for initial in (True, False):
            if not initial:
                yield "suites", "suites"
                if "topk_switch" in available:
                    yield "paddle-smoke", None
            selected = [name for name in available if (name in FIRST) == initial
                        and name not in ("bias_full", "nms_offset")]
            if selected:
                wait = ("--defer-router-audit",) if "ci" in selected else ()
                yield ("paired" if initial else "secondary"), "secondary", "--series", *selected, *wait


def after_boards(plans, gpus, phases):
    """Run cross-board consumers only after their input queues have finished."""
    if "controls" in phases:
        for row in plans["secondary"]:
            if (row["series"], row["name"]) == ("ci", "ids") and int(row["gpu"]) in gpus:
                yield int(row["gpu"]), ("router-audit", "secondary", "--only", "ci/ids")
        for gpu in gpus:
            if any(row["series"] == "nms_offset" and int(row["gpu"]) == gpu for row in plans["secondary"]):
                yield gpu, ("nms-offset", "secondary", "--series", "nms_offset")
            if any(row["series"] == "bias_full" and int(row["gpu"]) == gpu for row in plans["secondary"]):
                yield gpu, ("bias-models", "secondary", "--series", "bias_full")


def interrupted_models(root, plans, gpu):
    """Resume any interrupted model assignments before the controls-only phase."""
    recorded = {}
    for path in sorted(root.glob("attempts/interrupted/*/incident.json")):
        event = json.loads(path.read_text())
        if event["gpu"] == gpu:
            for file in event["files"]:
                if not (root / file).exists():
                    recorded[file] = event
    for group in ("panels", "supplements"):
        for task in plans[group]:
            event = recorded.get("source/experiments/merge/results/" + task["target"])
            if event:
                panel = task["series"] + "/" + task["name"]
                assert int(task["gpu"]) == gpu and (panel, task["stage"]) == (event["panel"], event["stage"])
                yield "retry-" + group, group, "--only", panel, "--stage", task["stage"]


def execute(root, gpu, batches):
    folder = root / "log"
    folder.mkdir(exist_ok=True)
    failures = []
    cores = ",".join(str(2 * gpu + k) for k in (0, 1, 16, 17))
    def note(name, status):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {name} gpu{gpu} {status}"
        print(line, flush=True)
        with (folder / "queues").open("a") as log:
            print(line, file=log)
    for name, group, *args in batches:
        cmd = ["taskset", "-c", cores, sys.executable, "-m"]
        if name == "paddle-smoke":
            from .dispatch import check
            out = root / "diagnostics/topk_switch"
            log = out / "45312-3.jsonl.gz"
            if log.exists():
                check(log, gpu)
            else:
                note(name, "START")
                smoke = [*cmd, "experiments.ada.guard", str(gpu), sys.executable, "-u", "-m",
                         "experiments.merge.topk_switch", "--run", "0", "--smoke", "--out", str(out)]
                with (folder / f"{name}{gpu}").open("a") as stream:
                    subprocess.run(smoke, stdout=stream, stderr=subprocess.STDOUT, check=True)
            cmd += ["experiments.merge.topk_switch_check", str(out)]
        elif group is None:
            from .audit import first
            from .dispatch import check
            previous = [p for p in root.glob("diagnostics/residency/*.jsonl.gz")
                        if first(p)["board"]["index"] == gpu]
            if previous:
                path, = previous
                check(path, gpu)
                note(name, "RETAINED")
                continue
            cmd += ["experiments.ada.guard", str(gpu), sys.executable, "-u", "-m", "experiments.ada.residency"]
        else:
            cmd += ["experiments.ada.dispatch", group, "--gpu", str(gpu), "--run", *args]
        note(name, "START")
        with (folder / f"{name}{gpu}").open("a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        note(name, rc)
        if rc:
            failures.append(name)
            if name == "paddle-smoke":
                break
    return failures


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=PHASES, nargs="+", default=PHASES)
    cli.add_argument("--gpu", type=int, choices=range(4), nargs="+", default=range(4))
    cli.add_argument("--run", action="store_true", help="Run the selected queues after writing all plans")
    args = cli.parse_args()
    root = Path(os.environ["ADA_ROOT"]).resolve()
    if not __debug__ or Path.cwd().resolve() != root / "source" or len(set(args.gpu)) != len(args.gpu):
        cli.error("Use a unique GPU list, enable assertions and run from ADA_ROOT/source")
    plans = prepare(root)
    work = {g: list(batches(plans, g, args.phase)) for g in args.gpu}
    if args.phase == ["controls"]:
        for g in args.gpu:
            work[g][:0] = interrupted_models(root, plans, g)
    for g, jobs in work.items():
        print("GPU", g, *(t[0] for t in jobs), flush=True)
    finish = list(after_boards(plans, args.gpu, args.phase))
    for g, job in finish:
        print("After the board queues, GPU", g, job[0], flush=True)
    if args.run:
        with ThreadPoolExecutor(max_workers=len(work)) as pool:
            futures = {g: pool.submit(execute, root, g, jobs) for g, jobs in work.items()}
            errors = {g: failed for g, f in futures.items() if (failed := f.result())}
        if finish:
            with ThreadPoolExecutor(max_workers=len(work)) as pool:
                futures = {g: pool.submit(execute, root, g, [job for board, job in finish if board == g])
                           for g in args.gpu if any(board == g for board, _ in finish)}
                for g, f in futures.items():
                    if failed := f.result():
                        errors.setdefault(g, []).extend(failed)
        if errors:
            raise SystemExit(f"Inspect failed groups and their monitor receipts: {errors}")
