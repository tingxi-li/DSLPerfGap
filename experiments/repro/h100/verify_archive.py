"""Check the archived H100 run without touching the live measurements.

The default checks manifests, file coverage and experiment progress. --rebuild
also creates fresh study copies and reruns offline readers. No GPU or model
weights are used. The discontinued benchmarks are outside this audit.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cutoff

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[2]
BASE = REPO / "experiments/results/NVIDIA_H100_PCIe"
GROUPS = ("merge", "pilot", "transfer")
AFTER_COAT_STAGES = {"forward_clock", "light", "greedy", "device_panels", "nms", "nms_spread",
                     "nms_rank", "nms_models", "nms_cap", "nms_heap", "nms_offset"}
AFTER_COAT_READERS = {"check_clock", "check_greedy", "check_light", "check_nms"}
AFTER_COAT_PANELS = {"light", "greedy", "greedy_inputs", "nms", "nms_spread", "nms_rank",
                     "nms_models", "nms_cap"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def shared_lock():
    run = Path(os.environ.get("STUDY_RUN", REPO / "work/h100-825"))
    lock = run / "audit/snapshot.lock"
    if lock.is_file():
        with lock.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            yield
    else:
        yield


def manifests(folder):
    files = set()
    for p in folder.rglob("*"):
        assert not p.is_symlink(), p
        if p.is_file():
            files.add(p)
    lists = {p for p in files if p.name.endswith("SHA256SUMS")
             or p.name.startswith("SHA256SUMS-") or p.suffix == ".sha256"}
    assert folder / "SHA256SUMS" in lists
    expected = {}
    for listing in sorted(lists):
        seen = set()
        for line in listing.read_text().splitlines():
            value, name = line.split("  ", 1)
            assert re.fullmatch("[0-9a-f]{64}", value), listing
            relative = Path(name)
            assert not relative.is_absolute() and ".." not in relative.parts, name
            path = listing.parent / relative
            assert path not in seen and expected.setdefault(path, value) == value, (listing, name)
            seen.add(path)
        assert seen, listing
    assert files - lists == set(expected), sorted((files - lists) ^ set(expected))[:10]
    for path, value in expected.items():
        assert digest(path) == value, path
    print(folder.name, len(lists), "manifests,", len(expected), "files verified", flush=True)


def packing_attempts(merge, progress):
    """Verify each failed preparation and the three authorized replacement runs."""
    keys = [f"bnb_scope/1949-smol17-{i}" for i in range(3)]
    folder = merge / "attempts/bnb_packing"
    failures = json.loads((folder / "failures.json").read_text())
    assert len(failures) == 2
    for i, expected in enumerate(("5df3e4426959218993b42bdc6a965be367d5c979bd825c8a8f00e098695588e6",
                                  "4176ffae62cab382d920b0a13fbd744f2d79db82308e70dbea152e4f2c02e829"), 1):
        path = folder / f"attempt-{i}/1949-smol17-0.jsonl.gz"
        assert digest(path) == expected
        with gzip.open(path) as f:
            env, cfg = map(json.loads, f)
        assert env["kind"] == "env" and env["seed"] == 903157
        assert [cfg[k] for k in ("kind", "model", "pr", "run")] == ["configuration", "smol17", 1949, 0]
        log = (path.parent / "worker.log").read_text()
        assert failures[i-1]["start"] in log and failures[i-1]["exit"] == 1
        assert "AssertionError: ('model.layers.0.self_attn.v_proj', torch.Size([16]), torch.Size([16]))" in log
    with (merge / "audit/workers.csv").open() as f:
        workers = list(csv.DictReader(f))
    attempts = list(map(json.loads, (merge / "audit/extras_attempts.jsonl").read_text().splitlines()))
    group = [t for t in attempts if t["name"] == "1949-smol17"]
    assert all(t["study"] == "bnb_scope" and not t["smoke"] for t in group)
    assert group[:2] == failures
    assert [(t["run"], t["exit"]) for t in group[:4]] == [(0, 1), (0, 1), (1, 1), (2, 1)]
    assert [t for t in attempts if t["exit"] != 0] == group[:4]
    assert all(t["state"] == "complete" and t["exit"] == "0" for t in workers)
    affected = [t for t in workers if t["file"] in keys]
    assert [t["file"] for t in affected] == keys
    for r, row in enumerate(group[2:4], 1):
        log = (folder / f"dependent-run-{r}.log").read_text()
        assert row["start"] in log and "AssertionError:" in log and "1949-smol17-0.jsonl.gz" in log
        assert 'records[-1]["kind"] == "done"' in log and "begin 1949-smol17 " not in log
    assert len(workers) == 228 and all(r["first_position"] == r["expected_position"] for r in workers)
    assert len(attempts) == 37 and attempts[34:] == group[4:]
    assert [(t["run"], t["exit"]) for t in group[4:]] == [(0, 0), (1, 0), (2, 0)]
    assert [t["attempts"] for t in affected] == ["3", "2", "2"]
    assert all(t["attempts"] == "1" for t in workers if t["group"] == "extras" and t not in affected)
    assert not progress["failed_preparations"]
    for r, key in enumerate(keys):
        with gzip.open(merge / "results" / (key + ".jsonl.gz")) as f:
            rows = list(map(json.loads, f))
        assert rows[0]["seed"] == 903157 + 10000*r and rows[1]["run"] == r
        assert rows[2]["kind"] == "packing_stream" and rows[2]["stream"] == "default" and not rows[2]["timed"]
        assert rows[3]["kind"] == "packed" and rows[3]["equal"] and rows[3]["n"] == 168
        assert sum(t["kind"] == "complete" for t in rows) == 9 and rows[-1]["kind"] == "done"
    prior = merge / "attempts/bnb_subset/results/tables/bnb"
    final = merge / "results/tables/bnb"
    for name, expected in (("nf4_path.csv", 45), ("nf4_eager.csv", 20)):
        with (prior / name).open() as f, (final / name).open() as g:
            subset, full = list(csv.DictReader(f)), list(csv.DictReader(g))
        assert len(subset) == expected and len(full)*5 == expected*6
        assert subset == [t for t in full if t["model"] != "smol17"]
    print("NF4 setup evidence and three recovered recordings verified. Other 30 workers ran once.", flush=True)


def series(merge, tail):
    """Check the order of first launches and the one authorized group recovery."""
    events = list(map(json.loads, (merge / "audit/through_coat.jsonl").read_text().splitlines()))
    jobs = [t["job"] for t in tail]
    retry = "0933-extras-extras"
    order = list(jobs)
    order.insert(order.index("0936-author-author_orders"), retry)
    assert [t["job"] for t in events[::2]] == order and len(events) == 2*len(order)
    stamps = [datetime.fromisoformat(t["utc"]) for t in events]
    assert stamps == sorted(stamps)
    launches = [int(t["log"].split(".")[-2]) for t in events[::2]]
    assert launches == sorted(set(launches))
    latest = {}
    for start, end in zip(events[::2], events[1::2], strict=True):
        job = start["job"]
        assert end["job"] == job and end["log"] == start["log"]
        assert start["phase"] == "begin"
        expected = "error" if job == retry and job not in latest else "end"
        assert end["phase"] == expected and end.get("code", 0) == int(expected == "error")
        if job in latest:
            assert job == retry
            assert start["command"] == latest[job]["command"] + ["--only", "1949-smol17"]
        latest[job] = start
    for t in tail:
        assert t["attempts"] == str(order.count(t["job"])) and latest[t["job"]]["log"] == t["log"]
        assert t["phase"] == "end"
    assert events[-1]["job"] == cutoff.LAST
    formal = latest[cutoff.LAST]["command"]
    assert formal[1:] == ["-u", "-m", "experiments.merge.coat_suite"]
    assert latest["0937-coat-coat_suite"]["command"] == formal + ["--smoke"]
    closing_logs(merge, events[-5::2])
    print("Verified", len(jobs), "ordered commands through CoaT and", len(order)-len(jobs), "group retry", flush=True)


def closing_logs(merge, ends):
    """Match the final three command logs to all raw records, including the untimed preflight."""
    folder = merge / "audit/queue"
    phases = ("results/author_orders", "attempts/coat_preflight", "results/coat")
    for event, phase, expected in zip(ends, phases, (408, 5, 15), strict=True):
        lines = (folder / event["log"]).read_text().splitlines()
        width = 5 if phase == "results/author_orders" else 3
        starts = [line.split()[1:width] for line in lines if line.startswith("BEGIN ")]
        finishes = [line.split()[1:width] for line in lines if line.startswith("END ")]
        assert starts == finishes and len(starts) == expected
        if phase == "results/author_orders":
            names = {f"{pr}-{run}-{rule}" for run, _, pr, rule in starts}
        else:
            names = {f"{model}-{run}" for model, run in starts}
        archived = {p.name.removesuffix(".jsonl.gz") for p in (merge / phase).glob("*.jsonl.gz")}
        assert len(names) == expected and names == archived
    queue = (folder / "queue.log").read_text().splitlines()
    assert all(any(t["log"] in line and f' end {t["job"]} ' in line for line in queue) for t in ends)
    launches = [line.split()[2] for line in queue if re.match(r"^\S+ begin \d{4}-", line)]
    assert launches[-1] == cutoff.LAST and " exit " in queue[-1]
    # The original EXIT trap expanded $? after date. Check the command journal
    # and the actual files above, independently of the wrapper's printed code.
    print("Verified 408 author jobs, 5 CoaT preflights and 15 measurements.",
          "Last launch", launches[-1], "queue closed", queue[-1].split()[0], flush=True)


def coverage(merge, complete):
    progress = json.loads((merge / "audit/progress.json").read_text())
    scope = progress["measurement_scope"]
    with (merge / "audit/commands.csv").open() as f:
        records = list(csv.DictReader(f))
    for study, phases in progress["commands"].items():
        assert phases == Counter(t["phase"] for t in records if t["study"] == study)
    following = [r for r in records if r["study"] == "following"]
    limit = cutoff.read(merge / "audit" / cutoff.MARKER, [r["job"] for r in following])
    skipped = scope.get("skipped_by_request", [])
    if limit:
        assert [r["job"] for r in following if r["phase"] == "skipped"] == limit["skipped"]
        for t in following[-len(limit["skipped"]):]:
            assert t["attempts"] == "0" and not t["log"] and not t["seconds"]
            assert t["utc"] == limit["utc"] and t["reason"] == limit["reason"]
        with (REPO / "experiments/merge/results/tables/inventory.csv").open() as f:
            keys = {r["arm"] + "/" + r["job"] for r in csv.DictReader(f)}
        assert skipped == sorted(cutoff.excluded_files(keys, limit))
    else:
        assert not skipped
    logs = list((merge / "results").rglob("*.jsonl.gz"))
    assert not {p.parent.name for p in logs}.intersection(limit["excluded_arms"] if limit else ())
    assert not progress["review"] and len(logs) == progress["complete_files"]
    assert len(logs) == scope["matched"] + len(progress["extra_h100_files"])
    assert scope["matched"] + scope["outstanding"] == scope["target"]
    assert scope["target"] + len(scope["incompatible"]) + len(skipped) == progress["eligible_a100_files"] == 2224
    print(progress["utc"], f'{scope["matched"]}/{scope["target"]} matched,',
          scope["outstanding"], "outstanding,", len(scope["incompatible"]), "incompatible,",
          len(skipped), "skipped by request", flush=True)
    if complete and scope["outstanding"]:
        raise SystemExit("The GPU study still has outstanding recordings")
    if complete:
        assert not (merge / "audit/remaining.txt").read_text().strip()
        assert progress["workers"] == {"models": {"complete": 195}, "extras": {"complete": 33}}
        commands = progress["commands"]
        assert commands["initial"] == {"end": 26}
        if limit:
            assert commands["following"] == {"end": 936, "blocked": 12, "skipped": 68}
            # Check actual launch order from each log's nanosecond timestamp.
            start = next(i for i, r in enumerate(following) if r["job"] == "0810-family-family")
            tail = following[start:-len(limit["skipped"])]
            assert tail[-1]["job"] == cutoff.LAST
            series(merge, tail)
            packing_attempts(merge, progress)
        else:
            assert commands["following"] == {"end": 1004, "blocked": 12}
        assert commands["pilot"] == {"end": 87}
        assert not progress["open_or_truncated"]
        assert len(scope["incompatible"]) == 12 and scope["target"] == 2212 - len(skipped)
        assert all(key.startswith("residency/") for key in scope["incompatible"])


def analysis_coverage(root, merge, complete):
    """Check the original reader list and both sets of additional comparison panels."""
    import device_pairs
    import inputs

    expected = set((root / "experiments/merge/a100_readers.txt").read_text().split())
    limited = (merge / "audit" / cutoff.MARKER).is_file()
    if limited:
        assert AFTER_COAT_READERS <= expected
        expected -= AFTER_COAT_READERS
    names = {p.stem for p in (merge / "audit/readers").glob("*.log")}
    found = {name.split("-")[0] for name in names}
    assert found <= expected, found - expected
    print("Reader coverage", len(found), "of", len(expected), flush=True)
    if complete:
        assert found == expected, expected - found
        # check_limits normally also runs reservations(), excluded by preflight.
        assert {"check_limits-operators", "check_limits-detector"} <= names
        if "check_consumers" not in names:
            parts = {part for name in names if name.startswith("check_consumers-")
                     for part in name.split("-")[1:]}
            assert parts == set("local full vision lm tails choices ranks numerators padding "
                                "remedies penalties shift_full".split()), parts
        assert (merge / "MODEL_CHECKS_SHA256SUMS").is_file()
    for relative, module in (("device", device_pairs), ("audit/inputs", inputs)):
        panels = {panel for p in (merge / relative).glob("SHA256SUMS-*")
                  for panel in p.name.removeprefix("SHA256SUMS-").split("-")}
        eligible = set(module.PANELS)
        if limited and relative == "device":
            assert AFTER_COAT_PANELS <= eligible
            eligible -= AFTER_COAT_PANELS
        assert panels <= eligible, panels - eligible
        print(relative, len(panels), "of", len(eligible), "panels", flush=True)
        if complete:
            assert panels == eligible, eligible - panels


def reader_checks(root, reports):
    """Construct commands from known reader names. Never execute archived shell text."""
    for report in sorted(reports.glob("*.log")):
        name, *parts = report.stem.split("-")
        assert re.fullmatch(r"check_[a-z_]+|recheck", name), name
        program = Path("experiments/merge") / (name + ".py")
        args = ["-I", "-S", str(program)]
        if name == "check_limits" and parts == ["detector"]:
            args = ["-I", "-S", "-c", f"import runpy; runpy.run_path({str(program)!r})['detector']()"]
        elif name == "check_limits" and parts == ["operators"]:
            args.append("--operators")
        elif name == "check_consumers" and parts:
            assert all(re.fullmatch("[a-z_]+", part) for part in parts)
            args.extend(["--only", *parts])
        else:
            assert not parts
        command, source = report.read_text().splitlines()[:2]
        assert command == shlex.join(["python", *args]), report
        assert source == f"{digest(root / program)}  {program}", report
        print("Rechecking", report.stem, flush=True)
        subprocess.run([sys.executable, *args], cwd=root, check=True)


def comparison_checks(merge):
    """Repeat comparisons using the frozen A100 repository and only the H100 snapshot."""
    import device_pairs
    import inputs
    import model_checks

    checked = set()

    def check(manifest, outputs):
        expected = {manifest.parent / row.split("  ", 1)[1]
                    for row in manifest.read_text().splitlines()}
        paths = {manifest.parent / rel for source, rel in outputs}
        assert paths == expected and len(paths) == len(outputs), manifest
        for source, rel in outputs:
            target = manifest.parent / rel
            assert digest(source) == digest(target), target
            checked.add(target)

    for relative, module in (("device", device_pairs), ("audit/inputs", inputs)):
        folder = merge / relative
        for manifest in sorted(folder.glob("SHA256SUMS-*")):
            panels = manifest.name.removeprefix("SHA256SUMS-").split("-")
            with TemporaryDirectory(prefix="h100-compare-") as directory:
                check(manifest, module.reports(panels, merge, Path(directory)))
        assert set(folder.glob("*.csv")) <= checked, folder
    models = merge / "MODEL_CHECKS_SHA256SUMS"
    if models.is_file():
        with TemporaryDirectory(prefix="h100-models-") as directory:
            check(models, model_checks.reports(merge, Path(directory)))
    print("Reproduced", len(checked), "cross-device and model audit files", flush=True)


def rebuild(run, jobs, complete):
    snapshot = run / "snapshot"
    merge = snapshot / "merge"
    root = run / "source"
    early = run / "early"
    # Some historical readers reconstruct the exact compiler flags at import time.
    # Match the isolated SM90 env.sh even when launched from an unconfigured shell.
    os.environ.update(STUDY_RUN=str(run), PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                      TORCH_CUDA_ARCH_LIST="9.0", ORT_ARCH="90", ATEN_ARCH="90",
                      GGML_ARCH="90", FRAMEWORK_ARCH="90", SM_MHZ="825", MEM_MHZ="1593",
                      OMP_NUM_THREADS="2", NUMEXPR_NUM_THREADS="1",
                      MERGE_DATA=str(run / "no_assets"), MERGE_CACHE=str(run / "no_cache"),
                      PILOT_DATA=str(run / "no_pilot_assets"), TRANSFER_CACHE=str(run / "no_transfer"),
                      TRANSFER_RAW=str(root / "experiments/transfer/results/raw"))
    subprocess.run([sys.executable, TOOLS / "port.py", "create", run, "--study", "source", "early"],
                   cwd=REPO, check=True)
    sys.path.insert(0, str(root))
    from experiments.merge import verify
    from tables import local_pilot

    reports = sorted(merge.glob("TABLES-*.sha256"))
    stages = verify.ordered([s for path in reports for s in path.stem.split("-")[1:]])
    assert stages and set(stages) <= set(verify.snapshot_stages())
    marker = merge / "audit" / cutoff.MARKER
    omitted = {"residency"}
    if marker.is_file():
        (run / "state").mkdir(exist_ok=True)
        shutil.copyfile(marker, run / "state" / marker.name)
        omitted.update(AFTER_COAT_STAGES)
    assert not omitted.intersection(stages), omitted.intersection(stages)
    if complete:
        assert set(verify.snapshot_stages()) - set(stages) == omitted
        assert (merge / "forecasts/address.json").is_file()
    analysis_coverage(root, merge, complete)
    output = root / "experiments/merge/results"
    shutil.copytree(merge / "results", output, ignore=shutil.ignore_patterns("tables"))
    evidence = merge / "audit/residency_preflight.csv"
    if evidence.is_file():
        (run / "audit").mkdir(exist_ok=True)
        shutil.copyfile(evidence, run / "audit" / evidence.name)
    subprocess.run([sys.executable, TOOLS / "progress.py", "--full"], cwd=root, check=True,
                   stdout=subprocess.DEVNULL)
    for name in ("inventory.csv", "hardware.csv", "coverage.csv", "cohort.csv", "validity.csv", "remaining.txt"):
        assert digest(run / "audit" / name) == digest(merge / "audit" / name), name
    fresh = json.loads((run / "audit/progress.json").read_text())
    prior = json.loads((merge / "audit/progress.json").read_text())
    assert not fresh["open_or_truncated"] and not fresh["review"]
    for field in ("measurement_scope", "extra_h100_files", "time_rows", "invalid_rows", "failed_rows", "samples_hw"):
        assert fresh[field] == prior[field], field
    print("Raw log inventory and hardware samples reproduced", flush=True)
    subprocess.run([sys.executable, TOOLS / "predictions.py"], cwd=root, check=True)
    # This is a published reference for the sensitivity analysis, not a new timing log.
    published = REPO / "experiments/pilot/results/published_h100.csv"
    assert digest(published) == "3f469dfd17a9e4e82eedcaec071b61943c98c82cd114b7591b8897691bd66c00"
    shutil.copyfile(published, snapshot / "pilot" / published.name)
    subprocess.run([sys.executable, "-m", "experiments.pilot.verify", "--out", snapshot / "pilot", "--recompute"],
                   cwd=early, env=dict(os.environ, PYTHONPATH=str(early)), check=True)
    for part in ("raw", "build", "tables"):
        shutil.copytree(snapshot / "transfer" / part, root / "experiments/transfer/results" / part)
    subprocess.run([sys.executable, "-m", "experiments.transfer.verify"], cwd=root, check=True)
    target = run / "rebuild"
    tables = verify.populate(merge / "results", target)
    if "bridge" in stages:
        local_pilot(target, snapshot)
    print("Rebuilding", len(stages), "completed stages", flush=True)
    verify.rebuild(target, stages, False, jobs)
    verify.compare(tables, merge / "results/tables", False)
    if (merge / "forecasts").exists():
        from address_forecast import verify as verify_forecast
        verify_forecast(merge, tables if "address_transfer" in stages else None)
    comparison_checks(merge)
    reader_checks(target, merge / "audit/readers")
    print("Offline rebuild verified", len(stages), "main stages and",
          len(list((merge / "audit/readers").glob("*.log"))), "standalone checks")


def main():
    if not __debug__:
        raise SystemExit("Python assertions must be enabled")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild", action="store_true", help="Repeat CPU analyses on a clean snapshot")
    cli.add_argument("--jobs", type=int, default=2, help="Parallel offline stage processes")
    cli.add_argument("--complete", action="store_true", help="Fail if feasible measurements are missing")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    with TemporaryDirectory(prefix="h100-archive-") as directory:
        run = Path(directory)
        with shared_lock():
            for group in GROUPS:
                manifests(BASE / group)
            coverage(BASE / "merge", args.complete)
            if args.rebuild:
                for group in GROUPS:
                    shutil.copytree(BASE / group, run / "snapshot" / group)
        if args.rebuild:
            rebuild(run, args.jobs, args.complete)


if __name__ == "__main__":
    main()
