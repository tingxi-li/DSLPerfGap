"""Offline archive audit, comparison to a local rebuild, or scoring of a new replay."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import alignment, binaries, build, diagnostics, effects, paths, records, upstream
from .design import CASES, HERE, RESULTS, read, sha, write


def from_local_build():
    """Validate a fresh cache against recorded sections without the original libraries."""
    build.verify_plan()
    binaries.verify(RESULTS / "build")
    objects = {(r["case"], r["variant"]): r for r in read(RESULTS/"build"/"objects.csv")}
    sections = read(RESULTS/"build"/"sections.csv")
    count = total = equal_files = 0
    for k in CASES:
        upstream.check(k)
        info = build.info(k)
        measured, launched = binaries.observed(k)
        for name, digest in measured.items():
            if name.endswith(".so"):
                continue
            assert info["files"][name] == digest, (k, name, "source differs")
        for variant in ("timer", "probe"):
            row = objects[k, variant]
            lib = build.root(k)/(variant+".so")
            host, device = binaries.analyze(lib, inspect=True)
            assert row["host"] == host, (k, variant, "host .text differs")
            expected = {r["kernel"]: r for r in sections if r["case"] == k and r["variant"] == variant}
            assert set(device) == set(expected) and launched <= device.keys(), (k, variant)
            for symbol, metadata in device.items():
                for name, value in metadata.items():
                    assert str(value) == expected[symbol][name], (k, variant, symbol, name, value)
            total += len(device)
            equal_files += sha(lib) == row["full"]
            count += 1
    assert count == 22 and total == 96
    print(f"Local rebuild matches {total} SM80 code sections and {count} host .text sections.")
    print(f"{equal_files}/{count} libraries also match as complete files. File identity is not required.")


def score(raw_dir, dest):
    """A fresh measurement need not have the same outcomes, provenance or binary hashes."""
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise SystemExit("Fresh scoring requires an empty --out directory.")
    if dest.resolve() in (records.TABLES.resolve(), raw_dir.resolve()):
        raise SystemExit("Use a separate directory for new tables.")
    archives, traces, times, probes = records.collect(raw_dir)
    outcome = effects.estimate_all(times, probes)
    for name, rows in dict(runs=archives, probes=traces, **outcome).items():
        write(dest / (name+".csv"), rows)
    write(dest/"scope.csv", diagnostics.compare_sources())
    write(dest/"transfer.csv", diagnostics.sense(read(dest/"evidence.csv")))
    print(f"Scored {len(archives)} runs from {raw_dir} in {dest}")
    for row in outcome["primary"]:
        print(row["case"], row.get("component", "control"), row["native_prediction"], row["reversal"])
    print("Inspect drift.csv and retain invalid and unresolved comparisons.")


def audit():
    """Regenerate in a private tree. Never write into the archived results directory."""
    with TemporaryDirectory(prefix="rq2-audit-") as tmp:
        dest = Path(tmp)
        effects.generate(dest)
        diagnostics.more(dest)
        alignment.build(dest)
        paths.build(dest)
        files = {f.name for f in dest.glob("*.csv")}
        assert files == {f.name for f in records.TABLES.glob("*.csv")}
        for name in sorted(files):
            assert sha(dest/name) == sha(records.TABLES/name), f"Regenerated {name} differs"
        print(f"All {len(files)} archived tables match byte for byte.", flush=True)
        binaries.verify(RESULTS/"build")
        subprocess.run([sys.executable, "-I", "-S", str(HERE/"crosscheck.py"), str(dest)], check=True)
        subprocess.run([sys.executable, "-m", "unittest", "experiments.transfer.test_effects"], check=True)


def main():
    if not __debug__:
        raise SystemExit("Assertions are required. Disable Python optimization.")
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true", help="check the current TRANSFER_CACHE against archived .text")
    group.add_argument("--raw", type=Path, help="score a separate, complete A100 replay in --out")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.raw is None) != (args.out is None):
        parser.error("--raw and --out must be supplied together")
    if args.build:
        from_local_build()
    elif args.raw:
        score(args.raw, args.out)
    else:
        audit()


if __name__ == "__main__":
    main()
