"""Copy completed Ada artifacts into an independent, portable archive. Never update the A100 tree."""
from argparse import ArgumentParser
import filecmp
import json
from pathlib import Path
import shutil
import subprocess

from .history import preserve
from . import bias, isolation, lineage, products, recovery
from .audit import first, meta, pack, verify, RESULTS
from .primary import BASE, read, write

SCHEDULES = ("primary", "panels", "secondary", "supplements", "suites", "occupancy", "fixtures")
SKIP = {
    "initial_native": "superseded",
    "routed_models": "incomplete_at_closeout",
    "residency": "infeasible_four_512_thread_blocks",
    "history/1174-0": "rejected_reference",
    "preflight/1174-0": "rejected_reference",
}


def sync(src, dst):
    if dst.exists():
        if not filecmp.cmp(src, dst, shallow=False):
            raise ValueError(f"Archive differs from {src} at {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def transfer(private, dest):
    for i in range(4):
        home = private / ("source/experiments/transfer/results" if i == 1 else f"repeats/gpu{i}")
        root = dest / "transfer" / f"gpu{i}"
        for src in home.glob("raw/*.jsonl.gz"):
            confirm(src, private, i)
            sync(src, root / "raw" / src.name)
        for folder in (["tables", "build"] if i == 1 else ["tables"]):
            for path in (home / folder).glob("*.csv"):
                sync(path, root / folder / path.name)


def confirm(path, private, expected=None):
    board = first(path)["board"]
    if expected is not None:
        assert board["index"] == expected, path
    mirror = private / "by-device" / board["uuid"] / path.relative_to(private)
    assert path.samefile(mirror), path
    status = json.loads((private / meta(board["monitor"])).read_text())
    assert status["status"] == 0 and status["uuid"] == board["uuid"] and status["index"] == board["index"]


def schedule(private):
    assigned = {}
    for group in SCHEDULES:
        for q in read(private / (group + ".csv")):
            name = q["target"]
            assert name not in assigned
            assigned[name] = dict(queue=group, **q)
    return assigned


def merge(private, dest, partial):
    src = private / "source/experiments/merge"
    for folder in ("results", "attempts"):
        for file in sorted((src / folder).glob("*/*.jsonl.gz")):
            if folder == "attempts" and not file.parent.name.endswith("_preflight"):
                continue
            target = dest / ("merge" if folder == "results" else "attempts") / file.parent.name / file.name
            if partial and (file.stat().st_nlink < 2 or not (private / meta(first(file)["board"]["monitor"])).is_file()):
                continue
            confirm(file, private)
            sync(file, target)
    for file in sorted((src / "results").glob("*.csv")):
        sync(file, dest / "merge" / file.name)
    # Written by flat_catalog, used by the "catalog" stage. This is a CPU
    # inspection of model shapes, separate from the compressed CUDA streams.
    sync(src / "results/flat_catalog.jsonl", dest / "merge/flat_catalog.jsonl")
    if (private / "lineage-clean").exists():
        for group in lineage.FILES.values():
            for name in group:
                sync(private / "lineage-clean" / name, dest / "review-build" / name)
    if not partial:
        # These are append-only during execution. Snapshot only at closeout.
        for gpu in range(4):
            sync(private / f"runs/gpu{gpu}/attempts.jsonl", dest / f"dispatch/gpu{gpu}.jsonl")
        sync(src / "results/attempts.jsonl", dest / "dispatch/panels.jsonl")
    for file in sorted(private.glob("diagnostics/*/*.jsonl.gz")):
        if partial and file.stat().st_nlink < 2:
            continue
        confirm(file, private)
        sync(file, dest / file.relative_to(private))
    for file in sorted(private.glob("replicas/gpu[0-3]/*/*.jsonl.gz")):
        if partial and (file.stat().st_nlink < 2 or not (private / meta(first(file)["board"]["monitor"])).is_file()):
            continue
        confirm(file, private, int(file.parents[1].name[-1]))
        sync(file, dest / file.relative_to(private))


def reconcile(private, dest, *, partial=False):
    assigned = schedule(private)
    verify_schedule(assigned, dest, dest / "tables", partial=partial)


def verify_schedule(assigned, dest, tables, *, partial=False):
    """Reconcile a generated schedule with raw files, seed by seed."""
    baseline = {f'{r["arm"]}/{r["job"]}.jsonl.gz': r for r in read(BASE / "tables/inventory.csv")}
    missing = set(baseline) - set(assigned)
    for name in missing:
        assert name.split("/")[0] in SKIP or name.removesuffix(".jsonl.gz") in SKIP, name
    assert len(missing) == 22
    outputs = {str(p.relative_to(dest / "merge")) for p in dest.glob("merge/*/*.jsonl.gz")}
    outputs.update(str(p.relative_to(dest)) for p in dest.glob("attempts/*/*.jsonl.gz"))
    assert not outputs - assigned.keys(), outputs - assigned.keys()
    probes = {"B": "preflight", "D": "check_lineage", "F": "check_replication"}
    rows = []
    for name in sorted(set(assigned) | set(baseline)):
        expected = assigned.get(name, {})
        path = dest / ("" if name.startswith("attempts/") else "merge") / name
        row = dict(target=name, queue="", series="", name="", stage="", gpu="", a100=int(name in baseline))
        row.update(expected)
        if name in missing:
            row["status"] = SKIP.get(name.split("/")[0], SKIP.get(name.removesuffix(".jsonl.gz")))
        elif name in outputs:
            env = first(path)
            assert int(row["gpu"]) == env["board"]["index"]
            row["status"] = "recorded"
            row["uuid"] = env["board"]["uuid"]
            if name in baseline:
                assert int(baseline[name]["seed"]) == env["seed"], name
        elif partial:
            row["status"] = "pending"
        else:
            assert row["queue"] == "primary" and row["series"] in probes and row["stage"] != "probe", name
            from .primary import contents, probe_status
            test = dest / "merge" / probes[row["series"]] / (row["name"] + "-0.jsonl.gz")
            env, records = contents(test)
            assert records and all(probe_status(events) != "ok" for events in records.values())
            row.update(status="no_valid_probe", uuid=env["board"]["uuid"])
        rows.append(row)
    write(tables / "schedule.csv", rows)
    print("Reconciled", len(outputs), "recorded files with", len(baseline), "archived entries")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("private", type=Path)
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--scaled-rebuild", type=Path, help="Second build's experiments/merge/results directory")
    cli.add_argument("--partial", action="store_true", help="Scratch only. Accept jobs still in flight.")
    opt = cli.parse_args()
    private = opt.private.resolve()
    out = opt.out.resolve()
    if not __debug__ or out.is_relative_to(BASE.parents[0]) or out in (private, private / "source"):
        cli.error("Enable assertions and choose an independent output directory")
    if opt.partial and out == RESULTS:
        cli.error("Use --out outside the release for incomplete runs")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=private / "source", text=True)
    out.mkdir(exist_ok=True, parents=True)
    revision = out / "revision.txt"
    if revision.exists():
        assert revision.read_text() == git
    else:
        revision.write_text(git)
    for filename in ("host.json", products.RECEIPT):
        if (private / filename).is_file():
            sync(private / filename, out / filename)
    for file in sorted((private / "rebuild_history").glob("*.csv")):
        sync(file, out / "rebuild_history" / file.name)
    transfer(private, out)
    merge(private, out, opt.partial)
    if opt.scaled_rebuild:
        for name in ("scaled_builds.csv", "scaled_code.csv"):
            sync(opt.scaled_rebuild / name, out / products.SCALED / name)
        products.scaled_inputs(out)
    reconcile(private, out, partial=opt.partial)
    preserve(private, out)
    recovery.preserve(private, out)
    isolation.preserve(private, out, partial=opt.partial)
    bias.preserve(private, out)
    pack(out, private)
    verify(out, out / "tables")


if __name__ == "__main__":
    main()
