"""Replicate the recorded workload on the local H100 in a measurement copy.

Use the copied locked.sh for mutual exclusion. A completed log is never reopened
for measurement. Individual launch logs and the attempt journal are append-only.
"""
from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from experiments.merge.build import HERE, RESULTS
from experiments.merge.cohort import completed
from experiments.merge.measure import Job, jobs
from experiments.merge.prepare import ROOT, check
import cutoff

BOARD = "GPU-75b115fe-6b88-87ea-95ac-e576283d07b6"
RUN = Path(os.environ["STUDY_RUN"]).resolve()
STATE = RUN / "state"
PRIMARY = frozenset(("released", "probe", "history", "gates", "cross", "ci"))
# Move independent operator panels ahead of the longer model campaigns.
# Leave the order, seed, process boundaries and dependencies within panels intact.
PANELS = (
    "ggml", "ort", "aten", "lanes", "lm",
    "warp", "framework", "bags", "segments", "mapping",
    "testgrid", "pivot", "parallel", "int4", "radix", "scaled",
    "topk", "suite", "submit", "properties", "geometry", "fw_dispatch",
    "bounds", "residency", "topk_switch", "pd_rank", "soft", "rollback",
    "iteration", "dtype", "transport", "joint", "snap", "packing", "gat",
    "flash_tiles", "append", "routing", "chain", "predecessor", "preceding_inputs",
    "dispatch_trace", "binding", "tile", "divisibility", "wan", "granule",
    "review_fix", "split_grid", "decode_history", "later_grid",
)


def targets():
    with (HERE / "a100_close.csv").open() as f:
        closing = {(r["module"], r["args"]): r["state"] for r in csv.DictReader(f)}
    seen = set()
    tasks = list(jobs())
    # These two final additions are listed in RQ_EVIDENCE and the closeout ledger.
    tasks.extend([Job("mapping", "mapping_suite", ("--smoke",)), Job("mapping", "mapping_suite")])
    for job in tasks:
        key = job.module, " ".join(map(str, job.args))
        if key in closing:
            assert key not in seen, key
            seen.add(key)
        if closing.get(key) != "paused":
            yield job
    assert seen == set(closing), set(closing) - seen


def schedule(tasks, phase, groups):
    ordered = [(f"{n:04d}-{j.group}-{j.module}", j) for n, j in enumerate(tasks, 1)]
    known = {j.group for j in tasks}
    assert len(tasks) == 1042 and PRIMARY | set(PANELS) <= known
    assert len(set(PANELS)) == len(PANELS) and PRIMARY.isdisjoint(PANELS)
    if phase == "initial":
        ordered = [item for item in ordered if item[1].group in PRIMARY]
    if phase == "following":
        ordered = [item for item in ordered if item[1].group not in PRIMARY]
        order = {k: n for n, k in enumerate(PANELS)}
        ordered.sort(key=lambda item: order.get(item[1].group, len(PANELS)))
    return [(ident, j) for ident, j in ordered if not groups or j.group in groups]


def hardware():
    def query(info):
        return subprocess.check_output(["nvidia-smi", "-i", "0", info, "--format=csv,noheader,nounits"],
                                       text=True).strip()
    device = query("--query-gpu=uuid,name,clocks.sm,clocks.gr,clocks.mem,power.limit").split(", ")
    if device != [BOARD, "NVIDIA H100 PCIe", "825", "825", "1593", "350.00"]:
        raise RuntimeError(f"GPU settings changed: {device}")
    clients = query("--query-compute-apps=pid")
    if clients:
        raise RuntimeError(f"Other GPU clients: {clients}")


def guard():
    if ROOT != RUN / "source" or ROOT == Path(__file__).resolve().parents[3]:
        raise RuntimeError("Use only in the separate measurement copy")
    if (RESULTS / "initial_native").exists() or (RESULTS / "clock_check.txt").exists():
        raise FileExistsError("Archived data in the recording directory")
    expected = dict(SM_MHZ="825", MEM_MHZ="1593", TORCH_CUDA_ARCH_LIST="9.0",
                    CUDA_VISIBLE_DEVICES="0", GGML_ARCH="90", ATEN_ARCH="90",
                    FRAMEWORK_ARCH="90", ORT_ARCH="90")
    for key, value in expected.items():
        if os.environ.get(key) != value:
            raise ValueError(key)
    check()
    hardware()


def event(phase, ident, **record):
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    item = dict(utc=when, job=ident, phase=phase, **record)
    with (STATE / "events.jsonl").open("a") as f:
        print(json.dumps(item), file=f)
    print(when, phase, ident, record, flush=True)


def execute(ident, job):
    # Any generated history or gate files belong only to this copy.
    command = job.command()
    marker = STATE / (ident + ".ok")
    path = job.path()
    if path:
        try:
            if completed(path):
                return True
        except (EOFError, gzip.BadGzipFile, IndexError, KeyError, ValueError) as exc:
            event("blocked", ident, path=str(path), reason=repr(exc))
            return False
    if not path and marker.is_file() and json.loads(marker.read_text()) == command:
        return True
    env = os.environ.copy()
    extra = {"vmoba": "wan", "snap": "pyg", "gat": "pyg"}.get(job.module)
    if extra:
        env["PYTHONPATH"] = str(Path(env["MERGE_DATA"]) / extra) + os.pathsep + env["PYTHONPATH"]
    settings = {}
    if job.module == "gn_prefix" and job.args[:2] == ("--model", "unet"):
        # The default allocator exhausted 79.18 GiB after 57 of 65 captures.
        # Keep the single randomized group and private pools for every graph.
        settings["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env.update(settings)
    hardware()
    log = RUN / "logs" / "measure" / f"{ident}.{time.time_ns()}.log"
    event("begin", ident, log=log.name, command=command, **settings)
    start = time.monotonic()
    with log.open("x") as stream:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    elapsed = round(time.monotonic() - start, 2)
    hardware()
    try:
        ok = not result.returncode and (not path or completed(path))
    except (EOFError, gzip.BadGzipFile, IndexError, KeyError, ValueError) as exc:
        event("incomplete", ident, log=log.name, seconds=elapsed, reason=repr(exc))
        return False
    if not ok:
        event("error", ident, log=log.name, code=result.returncode, seconds=elapsed)
        return False
    marker.write_text(json.dumps(command))
    event("end", ident, log=log.name, seconds=elapsed)
    return True


def checkpoint(group):
    # This audit never opens CUDA. All completed files and diagnostics are
    # retained even when a hardware sample or comparison needs review.
    program = Path(__file__).with_name("progress.py")
    result = subprocess.run([sys.executable, program, "--snapshot"], cwd=ROOT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if result.returncode:
        event("audit_attention", "checkpoint", code=result.returncode)
    if group in ("backend", "tuning", "mix", "mix_decode", "neighbors", "coat", "forward_clock",
                 "mlp_queue", "light", "greedy", "bags", "segments", "mapping", "nms_heap"):
        result = subprocess.run([sys.executable, program.with_name("archive.py"), "preflight"],
                                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if result.returncode:
            event("audit_attention", "preflight", code=result.returncode)


def check_residency():
    """Check each dtype/width for the prescribed occupancy step before timing."""
    from experiments.merge.residency_design import GROUPS
    # On resume the original four failed preflights and 12 exclusions must
    # stay unique. Only reuse them if both the live and archived evidence match.
    saved = RUN / "audit/residency_preflight.csv"
    if saved.is_file():
        from archive import BASE, digest
        from residency_check import check as verify_preflight
        panel_rows, files = verify_preflight(HERE, RUN, digest)
        with saved.open() as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in panel_rows]
        folder = BASE / "merge"
        hashes = {str(rel): digest(src) for src, rel in files}
        hashes["audit/residency_preflight.csv"] = digest(saved)
        assert len(hashes) == 9
        assert [digest(folder / rel) for rel in hashes] == list(hashes.values())
        manifest = (folder / "RESIDENCY_SHA256SUMS").read_text().splitlines()
        assert sorted(manifest) == sorted(f"{sha}  {rel}" for rel, sha in hashes.items())
        print("Verified existing residency exclusions", *GROUPS, flush=True)
        return set(GROUPS), True
    rejected = set()
    dest = HERE / "attempts" / f"residency_h100_{time.time_ns()}"
    dest.mkdir(exist_ok=False, parents=True)
    for panel in GROUPS:
        job = Job("residency", "residency", ("--group", panel, "--run", 0, "--smoke", "--out", dest))
        if not execute(f"preflight-residency-{panel}", job):
            rejected.add(panel)
    return rejected, False


def earlier_studies(group):
    """Opt in to separate earlier study copies while holding the same GPU lock."""
    study = {"mapping": "legacy", "models": "pilot"}.get(group)
    if not study or not (STATE / ("include-" + study)).is_file():
        return []
    hardware()
    result = subprocess.run([sys.executable, Path(__file__).with_name("supplement.py"),
                             study, "--run"], cwd=ROOT)
    hardware()
    archive = subprocess.run([sys.executable, Path(__file__).with_name("archive.py"), study],
                             cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    return [study] if result.returncode or archive.returncode else []


def main():
    tasks = list(targets())
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", choices=sorted({j.group for j in tasks}))
    parser.add_argument("--phase", choices=("all", "initial", "following"), default="all")
    parser.add_argument("--snapshot", action="store_true", help="Audit and copy raw data after every group")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="Retain failed logs and try independent tasks")
    args = parser.parse_args()
    selected = schedule(tasks, args.phase, args.group)
    if not selected:
        parser.error("No matching jobs")
    if not args.run:
        for ident, job in selected:
            print(ident, shlex.join(job.command()))
        return
    if not __debug__:
        raise SystemExit("Queue validation needs Python assertions")
    # Keep the original printable plan for audit, including all skipped jobs.
    order = [name for name, _ in schedule(tasks, "following", None)]
    limit = cutoff.read(STATE / cutoff.MARKER, order)
    if limit:
        if (STATE / (cutoff.LAST + ".ok")).exists():
            raise SystemExit("The recording has already reached the requested CoaT cutoff")
        skip = set(limit["skipped"])
        selected = [(name, job) for name, job in selected if name not in skip]
        if not selected:
            raise SystemExit("All requested jobs are past the CoaT cutoff")
        print("Stopping after", limit["last"], "with", len(skip), "excluded commands", flush=True)
    guard()
    STATE.mkdir(exist_ok=True)
    (RUN / "logs" / "measure").mkdir(exist_ok=True)
    with (STATE / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        errors, blocked = [], set()
        group = None
        incompatible, already_blocked = set(), False
        for ident, job in selected:
            if args.snapshot and group is not None and group != job.group:
                checkpoint(group)
            if args.phase == "following" and not args.group and group != job.group:
                errors.extend(earlier_studies(group))
                if errors and not args.keep_going:
                    break
            if job.group == "residency" and group != job.group:
                incompatible, already_blocked = check_residency()
            group = job.group
            if group == "residency" and job.args[1] in incompatible:
                if already_blocked:
                    continue
                event("blocked", ident, reason="occupancy preflight failed", panel=job.args[1])
                errors.append(ident)
                if not args.keep_going:
                    break
            elif group in blocked:
                event("blocked", ident, reason="preflight failed")
                errors.append(ident)
            elif not execute(ident, job):
                errors.append(ident)
                if "--smoke" in job.args:
                    blocked.add(group)
                if not args.keep_going:
                    break
            if limit and ident == cutoff.LAST:
                break
        if args.snapshot:
            checkpoint(group)
        if errors:
            raise SystemExit(f"Inspect failed measurements {errors}")


if __name__ == "__main__":
    main()
