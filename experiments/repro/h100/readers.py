"""Run the study's standalone Python readers on a fresh H100 archive copy."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from archive import BASE, REPO, ROOT, RUN, digest, publish
from progress import snapshot_lock
from tables import validate, verify


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    study = Path("experiments/merge")
    options = sorted(p.stem for p in (ROOT / study).glob("check_*.py")) + ["recheck"]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("readers", nargs="+", choices=options)
    section = parser.add_mutually_exclusive_group()
    section.add_argument("--operators", action="store_true", help="Run only check_limits.py --operators")
    section.add_argument("--detector", action="store_true", help="Run only the detector section of check_limits.py")
    section.add_argument("--only", nargs="+", help="Run the listed check_consumers.py sections")
    args = parser.parse_args()
    if (args.operators or args.detector) and args.readers != ["check_limits"]:
        parser.error("--operators and --detector are supported only by check_limits")
    if args.only and (args.readers != ["check_consumers"] or len(set(args.only)) != len(args.only)):
        parser.error("--only requires check_consumers and unique section names")
    folder = BASE / "merge"
    with TemporaryDirectory(prefix="h100-standalone-") as d:
        tmp = Path(d)
        with snapshot_lock():
            tables = verify.populate(folder / "results", tmp)
            validate(tables.parent)
            shutil.copytree(folder / "results/tables", tables, dirs_exist_ok=True)
            expected = {}
            for manifest in folder.glob("TABLES-*.sha256"):
                for line in manifest.read_text().splitlines():
                    sha, path = line.split("  ", 1)
                    key = Path(path).relative_to("results/tables")
                    assert expected.setdefault(key, sha) == sha
        assert expected == {p.relative_to(tables): digest(p) for p in tables.rglob("*") if p.is_file()}
        reports = []
        for name in args.readers:
            path = study / (name + ".py")
            cmd = [sys.executable, "-I", "-S", str(path)]
            suffix = ""
            if args.operators:
                cmd.append("--operators")
                suffix = "-operators"
            elif args.detector:
                # The default program calls reservations() before detector().
                # On H100 that protocol failed its occupancy preflight.
                cmd = [sys.executable, "-I", "-S", "-c",
                       f"import runpy; runpy.run_path({str(path)!r})['detector']()"]
                suffix = "-detector"
            elif args.only:
                cmd.extend(["--only", *args.only])
                suffix = "-" + "-".join(args.only)
            print("Reading", path, flush=True)
            text = subprocess.check_output(cmd, cwd=tmp, text=True)
            print(text, end="", flush=True)
            report = tmp / (name + suffix + ".log")
            command = shlex.join(["python", *cmd[1:]])
            report.write_text(f"{command}\n{digest(tmp / path)}  {path}\n{text}")
            reports.append((report, Path("audit/readers") / report.name))
        with snapshot_lock(write=True):
            publish(folder, reports, "READERS-" + "-".join(p.stem for p, _ in reports) + ".sha256")


if __name__ == "__main__":
    main()
