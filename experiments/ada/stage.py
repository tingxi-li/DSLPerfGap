"""Stage an SM89 measurement tree outside the versioned A100 archive."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from experiments.merge.prepare import ROOT, copy, sources

HERE = Path(__file__).resolve().parent
PATCH = HERE / "sm89.patch"


def duplicate(src, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)


def input_digests(folder):
    """Extract only K/M input digests. Timings never enter fixture generation."""
    folder.mkdir(exist_ok=True, parents=True)
    for group in ("aten", "lm"):
        paths = sorted((ROOT / "experiments/merge/results" / group).glob("*.jsonl.gz"))
        assert len(paths) == 24
        for path in paths:
            with gzip.open(path, "rt") as f:
                cases = [row for line in f if (row := json.loads(line))["kind"] == "case"]
            inputs = {q["index"]: q["hashes"] if group == "aten" else q["meta"]["input"] for q in cases}
            assert inputs and set(inputs) == set(range(len(cases)))
            name = group + "-inputs-" + path.name.removesuffix(".jsonl.gz") + ".json"
            (folder / name).write_text(json.dumps(inputs, sort_keys=True) + "\n")


def stage(dest, *, offline=False):
    dest = Path(dest).resolve()
    if dest == ROOT or ROOT in dest.parents or dest.exists():
        raise ValueError("Choose a new directory outside the repository")
    if offline:
        # Reports also work in an unpacked artifact without .git or CUDA.
        dest.mkdir(parents=True)
        for path in sources():
            duplicate(path, dest / path.relative_to(ROOT))
    else:
        copy(dest)
    for package in ("transfer", "ada"):
        for path in (ROOT / "experiments" / package).iterdir():
            if path.is_file():
                duplicate(path, dest / path.relative_to(ROOT))
    tables = ROOT / "experiments/merge/results/tables"
    duplicate(tables / "change_index.csv", dest / "experiments/transfer/reference/change_index.csv")
    for name in ("change_index.csv", "workload_index.csv", "inventory.csv", "topk_native.csv"):
        duplicate(tables / name, dest / "experiments/ada/reference" / name)
    input_digests(dest / "experiments/ada/reference")
    merge = dest / "experiments/merge"
    (merge / "results").mkdir()
    # Preserve exact original files for the frozen protocol digests.
    for line in PATCH.read_text().splitlines():
        if line.startswith("--- a/experiments/"):
            rel = Path(line.removeprefix("--- a/"))
            if rel.parts[1] in ("merge", "pilot"):
                duplicate(ROOT / rel, merge / "provenance" / ("original_" + rel.parts[1]) / rel.name)
    # Two historical protocol lists also name A100 build receipts.
    for name in ("framework_builds.csv", "fw_dispatch_builds.csv"):
        duplicate(tables.parent / name, merge / "provenance/original_merge/results" / name)
    for flags in (["--check"], []):
        subprocess.run(["git", "apply", *flags, PATCH], cwd=dest, check=True)
    subprocess.run(["git", "apply", "--reverse", "--check", PATCH], cwd=dest, check=True)
    if "sudo" in (merge / "locked.sh").read_text():
        raise RuntimeError("Read-only launcher not installed")
    print("SM89 patch", sha256(PATCH.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
