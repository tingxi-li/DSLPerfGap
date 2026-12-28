"""Replay or independently re-score all four RQ2 replicas in the staged tree."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .dispatch import BOARDS, check

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = 1
HERE = ROOT / "experiments" / "transfer"
STAGES = ("effects", "diagnostics", "alignment", "paths")


def location(i):
    if i == PRIMARY:
        return HERE / "results"
    return Path(os.environ["ADA_ROOT"]) / "repeats" / f"gpu{i}"


def run(i, phase):
    from experiments.transfer.design import CASES, ROUNDS, SMOKE
    from experiments.transfer.records import raw, validate_record
    from experiments.transfer.build import info
    folder = location(i) / "raw"
    cores = ",".join(str(i * 2 + k) for k in (0, 1, 16, 17))
    for trial in ((SMOKE,) if phase == "smoke" else ROUNDS):
        for key in CASES:
            path = raw(key, trial, folder)
            if trial != SMOKE:
                check(raw(key, SMOKE, folder), i)
            if not path.exists():
                cmd = ["taskset", "-c", cores, sys.executable, "-m", "experiments.ada.guard", str(i),
                       sys.executable, "-u", "-m", "experiments.transfer.suite", key, str(trial), "--out", folder]
                subprocess.run(cmd, check=True, cwd=ROOT)
            check(path, i)
            assert validate_record(key, trial, folder)[1] == info(key)


def score(i, dest, archive=None):
    """Copy just the readers, link the raw inputs, and verify each board in isolation."""
    raw = (archive / f"gpu{i}" if archive else location(i)) / "raw"
    build = (archive / f"gpu{PRIMARY}" if archive else location(PRIMARY)) / "build"
    with TemporaryDirectory(prefix="ada-transfer-") as scratch:
        cwd = Path(scratch)
        for package in ("transfer", "pilot", "merge", "ada"):
            src = ROOT / "experiments" / package
            target = cwd / "experiments" / package
            target.mkdir(parents=True)
            for path in src.iterdir():
                if path.is_file() and (package != "merge" or path.name in {"locked.sh", "driver_graph.py"}):
                    shutil.copy2(path, target / path.name)
        transfer = cwd / "experiments" / "transfer"
        shutil.copytree(HERE / "reference", transfer / "reference")
        result = transfer / "results"
        result.mkdir()
        (result / "raw").symlink_to(raw, target_is_directory=True)
        (result / "build").symlink_to(build, target_is_directory=True)
        env = dict(os.environ, PYTHONPATH=str(cwd), CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                   OPENBLAS_CORETYPE="Haswell",
                   NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")
        for stage in (*STAGES, "verify"):
            subprocess.run([sys.executable, "-m", "experiments.transfer." + stage],
                           cwd=cwd, env=env, check=True)
        with (result / "tables" / "runs.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 44 and len({r["uuid"] for r in rows}) == 1
        assert sum(int(r["samples"]) for r in rows) == 250914
        if dest.exists():
            def files(path):
                return {p.name: p.read_bytes() for p in path.glob("*.csv")}
            if files(dest) != files(result / "tables"):
                raise ValueError(f"Regenerated tables differ from {dest}")
        elif archive:
            raise FileNotFoundError(dest)
        else:
            shutil.copytree(result / "tables", dest)
        print("Verified", i, rows[0]["uuid"], dest, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("smoke", "time", "score"))
    cli.add_argument("--gpu", type=int, nargs="+", choices=BOARDS, default=BOARDS)
    cli.add_argument("--archive", type=Path, help="Check archived gpuN/{raw,tables} in a staged tree")
    opts = cli.parse_args()
    if opts.archive:
        opts.archive = opts.archive.resolve(strict=True)
        if opts.action != "score" or not (HERE / "reference/change_index.csv").is_file():
            cli.error("Use score --archive from an SM89 staging copy")
    if not __debug__ or (not opts.archive and ROOT != Path(os.environ["ADA_ROOT"]).resolve() / "source"):
        cli.error("Run from a new measurement tree with assertions enabled")
    def execute(gpu):
        if opts.action == "score":
            source = opts.archive / f"gpu{gpu}" if opts.archive else location(gpu)
            score(gpu, source / "tables", opts.archive)
        else:
            run(gpu, opts.action)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(execute, dict.fromkeys(opts.gpu)))


if __name__ == "__main__":
    main()
