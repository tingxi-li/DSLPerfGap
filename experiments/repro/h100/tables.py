"""Rebuild selected panels twice on CPU before archiving their CSV tables.

Source env.sh first. The first pass reads the sealed H100 snapshots. The
second pass receives the same recordings and a fresh tree without the tables
from the first pass. Nothing is published if either pass or comparison fails.
"""
from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.merge import verify
from archive import BASE, REPO, ROOT, RUN, digest, publish
from progress import snapshot_lock


def validate(results):
    audit = BASE / "merge/audit"
    report = json.loads((audit / "progress.json").read_text())
    if report["review"]:
        raise ValueError(report["review"])
    with (audit / "inventory.csv").open() as f:
        expected = {}
        for row in csv.DictReader(f):
            assert row["gpu"] == "NVIDIA H100 PCIe" and not row["review"], row
            path = Path(row["arm"]) / (row["job"] + ".jsonl.gz")
            assert path not in expected
            expected[path] = row["file_sha"]
    actual = {p.relative_to(results): digest(p) for p in results.rglob("*.jsonl.gz")}
    assert len(actual) == report["complete_files"] and actual == expected, "Check snapshot and retry"


def local_pilot(folder, base=BASE):
    """The historical A100 references in the scaffold cannot enter this comparison."""
    from experiments.merge.stats import data, flatten_hw

    archive = base / "pilot"
    manifest = archive / "SHA256SUMS"
    if not manifest.is_file():
        raise SystemExit("The local H100 pilot has not been archived yet")
    expected = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert name not in expected
        expected[name] = sha
    dest = folder / "experiments/pilot/results"
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    assert len(files) == 57 and all(p.name.endswith(".jsonl.gz") for p in files)
    for target in files:
        key = target.relative_to(dest).as_posix()
        src = archive / key
        assert digest(src) == expected[key], key
        records = data(src)
        assert records[0]["kind"] == "env" and records[0]["gpu"] == "NVIDIA H100 PCIe", key
        assert records[-1]["kind"] == "done", key
        samples = list(flatten_hw(records))
        assert samples and all((v["sm"], v["mem"], v["other"]) == (825, 1593, 0)
                               for v in samples), key
        shutil.copyfile(src, target)
        assert digest(target) == expected[key]
    print("Verified and installed H100 pilot references in the temporary copy", len(files), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, nargs="+", choices=verify.STAGES)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    stages = verify.ordered(args.stage)
    if "bridge" in stages and not (BASE / "pilot/SHA256SUMS").is_file():
        raise SystemExit("Wait for the local H100 pilot before analyzing its overlap")
    name = "TABLES-" + "-".join(args.stage) + ".sha256"
    print("Stages", *stages, flush=True)
    with TemporaryDirectory(prefix="h100-reports-") as tmp:
        first, second = Path(tmp) / "first", Path(tmp) / "second"
        with snapshot_lock():
            left = verify.populate(BASE / "merge/results", first)
            validate(left.parent)
        right = verify.populate(left.parent, second)
        for folder in (first, second):
            if "bridge" in stages:
                local_pilot(folder)
            verify.rebuild(folder, stages, False, args.jobs)
        verify.compare(right, left, False)
        files = [(left / key, Path("results/tables") / key) for key in verify.inventory(left)]
        with snapshot_lock(write=True):
            if "address_transfer" in stages and (BASE / "merge/forecasts").exists():
                from address_forecast import verify as verify_forecast
                verify_forecast(BASE / "merge", left)
            publish(BASE / "merge", files, name)


if __name__ == "__main__":
    main()
