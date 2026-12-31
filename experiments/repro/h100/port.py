"""Create fresh H100 study copies or verify the applied source changes.

Never modifies the checked-in A100 study. Uses only the Python standard
library and git. The two pilot result trees serve different purposes.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
EX = Path("experiments")
MERGE = EX / "merge"
PROV = MERGE / "provenance" / "pre_h100"
SKIP = shutil.ignore_patterns("results", "attempts", "__pycache__", "h100")
GROUPS = ("source", "early", "legacy")
EXTRA = ("results/framework_builds.csv", "results/fw_dispatch_builds.csv")
GRID = ("workload_index.csv", "review_coordinates_inputs.csv", "topk_native.csv")
GRID_REFERENCE = MERGE / "reference/a100_grid"
ORDER_REFERENCE = EX / "pilot/reference/a100_orders/baseline_checks.csv"


def pilot_selection():
    """Only the columns needed to recover the frozen pilot input sets and order."""
    buf = StringIO()
    names = ("entry", "mode", "development", "admit", "dev_baseline")
    writer = csv.DictWriter(buf, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    with (ROOT / EX / "pilot/results/baseline_checks.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["mode"] == "preferred"]
    assert len(rows) == len({r["entry"] for r in rows}) == 32
    assert sum(r["admit"] == "True" for r in rows) == 24
    writer.writerows({k: row[k] for k in names} for row in rows)
    return buf.getvalue().encode()


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def copy(original, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(original, target)


def create(folder, study):
    if folder.exists():
        raise FileExistsError(folder)
    if study == "source":
        subprocess.run([sys.executable, "-m", "experiments.merge.prepare", "copy",
                        "--directory", folder], check=True, cwd=ROOT)
        path = EX / "transfer"
        shutil.copytree(ROOT / path, folder / path, ignore=SKIP)
        copy(ROOT / MERGE / "results/tables/change_index.csv",
             folder / path / "reference/change_index.csv")
        for file in EXTRA:
            copy(ROOT / MERGE / file, folder / PROV / file)
        for file in GRID:
            copy(ROOT / MERGE / "results/tables" / file, folder / GRID_REFERENCE / file)
    else:
        subprocess.run(["git", "clone", "--local", "--quiet", "--no-checkout",
                        ROOT, folder], check=True)
        paths = ["ViperBench", "AKO4ALL", EX / "cliff", EX / "opt_kernels", EX / "repro"]
        if study == "early":
            paths.append(EX / "pilot")
        for path in paths:
            shutil.copytree(ROOT / path, folder / path, ignore=SKIP)
        for file in (ROOT / EX).iterdir():
            if file.suffix in {".py", ".md", ".sh"} and file.is_file():
                copy(file, folder / EX / file.name)
        tuning = Path("ViperBench/results/tuning_cache.json")
        copy(ROOT / tuning, folder / tuning)
        if study == "early":
            (folder / ORDER_REFERENCE).parent.mkdir(exist_ok=True, parents=True)
            (folder / ORDER_REFERENCE).write_bytes(pilot_selection())
        if study == "legacy":
            kernels = Path("AKO4ALL/results/optimized")
            shutil.copytree(ROOT / kernels, folder / kernels, ignore=SKIP)
            (folder / EX / "results").mkdir()
            return
    files = json.loads((TOOLS / (study + ".json")).read_text())
    for name, pair in files.items():
        if digest(folder / name) != pair["original"]:
            raise ValueError(f"Source changed: {name}")
        if MERGE in Path(name).parents:
            copy(folder / name, folder / PROV / Path(name).relative_to(MERGE))
    subprocess.run(["git", "apply", "--whitespace=nowarn", TOOLS / (study + ".patch")],
                   check=True, cwd=folder)


def verify(folder, study):
    if study == "legacy":
        checked = 0
        for p in folder.rglob("*.py"):
            rel = p.relative_to(folder)
            if digest(ROOT / rel) != digest(p):
                raise ValueError(f"Legacy source changed: {p}")
            checked += 1
        if checked < 100 or not (folder / "AKO4ALL/results/optimized/matmul_triton.py").exists():
            raise ValueError("Missing legacy source files")
        print(study, checked, "legacy sources verified")
        return
    files = json.loads((TOOLS / (study + ".json")).read_text())
    for name, pair in files.items():
        if digest(folder / name) != pair["h100"] or digest(ROOT / name) != pair["original"]:
            raise ValueError(f"Source does not match the H100 manifest: {name}")
        if MERGE in Path(name).parents:
            p = folder / PROV / Path(name).relative_to(MERGE)
            if digest(p) != pair["original"]:
                raise ValueError(f"Missing A100 provenance: {name}")
    if study == "early" and (folder / ORDER_REFERENCE).read_bytes() != pilot_selection():
        raise ValueError("Frozen A100 pilot selection does not match")
    if study == "source":
        for name in GRID:
            if digest(ROOT / MERGE / "results/tables" / name) != digest(folder / GRID_REFERENCE / name):
                raise ValueError(f"Frozen A100 grid selection: {name}")
        for name in EXTRA:
            if digest(ROOT / MERGE / name) != digest(folder / PROV / name):
                raise ValueError(f"Build provenance: {name}")
        if digest(ROOT / MERGE / "results/tables/change_index.csv") != digest(
                folder / EX / "transfer/reference/change_index.csv"):
            raise ValueError("PR overlap reference")
    print(study, len(files), "H100 source changes verified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("create", "verify"))
    p.add_argument("run", type=Path)
    p.add_argument("--study", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    args = p.parse_args()
    run = args.run.resolve()
    if run == ROOT or ROOT / EX in (run, *run.parents):
        p.error("Use a separate workspace outside experiments/")
    for study in args.study:
        folder = run / study
        if args.action == "create":
            create(folder, study)
        verify(folder, study)


if __name__ == "__main__":
    main()
