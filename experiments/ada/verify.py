"""Check the portable SM89 archive. The default check uses only the Python standard library.

--full also regenerates all reader outputs in isolation, including RQ2,
the assignment of work to devices, and the downstream device tables.
--publish creates release tables after the raw and report archives exist.
"""
from argparse import ArgumentParser
from collections import Counter
import filecmp
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (address, alignment, archive, audit, bias, compare_transfer, fixture_report, held_pairs, history, isolation, journal, launches,
               lineage, mechanisms, models, neighbors, nms, panels, placement, primary, products, recovery, replica_report, reports,
               regimes, routes, screening, studies, topk_switch)
from .primary import BASE, HERE, read, write

RESULTS = HERE / "results"
PARTS = dict(primary=524, panels=195, secondary=894, supplements=63,
             suites=592, occupancy=16, fixtures=64)
BOARD_TABLES = {str(path.relative_to(RESULTS)) for name in panels.PANEL_NAMES
                for path in panels.locations(name, RESULTS) if path.is_relative_to(RESULTS)}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(root):
    """Cover all released bytes, including build receipts and telemetry."""
    for p in sorted(root.rglob("*")):
        if p == root / "sha256.csv":
            continue
        assert not p.is_symlink(), p
        if p.is_file():
            yield dict(file=str(p.relative_to(root)), bytes=str(p.stat().st_size), sha256=digest(p))


def checksums(root):
    expected = read(root / "sha256.csv")
    files = {r["file"]: r for r in expected}
    assert len(files) == len(expected) > 0
    for q in inventory(root):
        assert files.pop(q["file"], None) == q, q["file"]
    assert not files, list(files)[:5]
    print("Verified", len(expected), "file digests", flush=True)


def capacity(root, out):
    """Verify the hardware limit independently of the timed intervention."""
    builds = read(root / "merge/bounds_builds.csv")
    assert builds and {q["arch"] for q in builds} == {"89"}
    by_gpu = {}
    groups = {"p16n4096", "p16n32768", "p32n4096", "p32n32768"}
    for p in sorted(root.glob("diagnostics/residency/*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            env, config, *cases, verdict, done = map(json.loads, f)
        board = env["board"]
        assert env["kind"] == "env" and env["seed"] == 60314
        assert board["index"] not in by_gpu and p.name == board["uuid"] + ".jsonl.gz"
        # The original recorder indexes by basename. Here it records the
        # imported capture implementation under the shared residency.py key.
        assert env["digest"]["residency.py"] == digest(BASE.parent / "residency.py")
        assert config["kind"] == "configuration" and config["builds"] == builds
        device = config["device"]
        assert device["sm"] == board["sms"] == 142
        assert device["max_threads"] == board["threads_per_sm"] == 1536
        assert device["max_blocks"] == 24 and config["required_blocks"] == 4
        assert len(cases) == 8
        assert {(r["group"], r["arm"]) for r in cases} == {(g, a) for g in groups for a in ("cap", "new")}
        rows = by_gpu[board["index"]] = []
        for case in cases:
            assert case["kind"] == "capacity" and case["block"] == [512, 1, 1]
            assert case["grid"] == [5, 1, 1] and case["dynamic"] == 0
            limit = device["max_threads"] // case["block"][0]
            assert 0 < case["max_active"] <= limit < config["required_blocks"]
            rows.append(dict(gpu=board["index"], uuid=board["uuid"], group=case["group"],
                             arm=case["arm"], threads=512, sm_threads=device["max_threads"],
                             registers=case["function"]["registers"], max_active=case["max_active"],
                             thread_limit=limit, required=config["required_blocks"]))
        assert verdict["kind"] == "outcome" and verdict["status"] == "infeasible"
        assert verdict["reason"] == "four_512_thread_blocks_exceed_sm_limit" and done["kind"] == "done"
    assert set(by_gpu) == set(range(4))
    write(out / "capacity.csv", (r for i in range(4) for r in by_gpu[i]))


def scheduling(root, out):
    assigned = {}
    for q in read(root / "tables/schedule.csv"):
        if not q["queue"]:
            continue
        task = {k: q[k] for k in ("queue", "gpu", "series", "name", "stage", "target")}
        assert task["target"] not in assigned
        assigned[task["target"]] = task
    assert Counter(q["queue"] for q in assigned.values()) == PARTS
    archive.verify_schedule(assigned, root, out)


def core(root, out):
    """Run the independent raw-block reanalysis and check the A100 reference."""
    raw = root / "merge"
    previous = primary.rebuild(BASE, historical=True)
    current = primary.rebuild(raw)
    primary.device_tables(previous[1], current[1], out)
    primary.compare(previous, current, out)
    write(out / "primary_exclusions.csv", primary.failures(current[1], raw))
    alignment.compare(raw, out)
    routes.compare(raw, out)
    launches.compare(raw, out)
    compare_transfer.compare(root / "transfer", out)
    capacity(root, out)
    return previous, current


def regenerate(root, out, *, downstream):
    audit.verify(root, out)
    scheduling(root, out)
    journal.verify(root, out)
    history.verify(root, out)
    recovery.verify(root, out)
    isolation.verify(root, out)
    bias.verify(root, out)
    nms.verify(root, out)
    nms.compare(root / "merge", root / "reports", out)
    recovery.nf4(root, out)
    products.verify(root, out)
    lineage.verify(root, out)
    previous, current = core(root, out)
    alignment.grouped(root / "merge", out)
    regimes.compare(root / "reports", out)
    screening.compare(previous[1], current[1], root / "reports", out)
    held_pairs.compare(previous[1], current[1], root / "reports", out)
    primary.check_index(*current, root / "reports")
    fixture_report.verify(root / "merge", out, baseline=previous, native=current)
    replica_report.verify(root, out, baseline=previous)
    replica_report.evidence(root, out)
    if downstream:
        for name in panels.PANEL_NAMES:
            panels.join(name, root / "reports", out)
        panels.confirm_primary(root / "reports", out)
    # Even without the legacy readers, validate every row against its immutable
    # fingerprint, metadata, A100 values, empty GH200 fields and device schema.
    tables = out if downstream else root / "tables"
    reports.coverage(root, out, tables)
    panels.summarize(tables, out)
    models.compare(root / "reports", tables, out)
    studies.compare(root / "reports", out)
    mechanisms.compare(root / "reports", out)
    neighbors.compare(root / "reports", tables, out)
    placement.compare(root / "reports", out)
    address.compare(root / "merge", root / "reports", out)
    routes.suite(root, out)
    routes.submissions(root / "reports", out)
    topk_switch.compare(root, out)


def compare_tables(root, rebuilt, *, downstream):
    published = root / "tables"
    def lookup(path):
        return {str(p.relative_to(path)): p for p in path.rglob("*.csv")}
    a, b = lookup(published), lookup(rebuilt)
    expected = a.keys() if downstream else a.keys() - BOARD_TABLES
    assert expected == b.keys(), expected ^ b.keys()
    for name, file in b.items():
        assert filecmp.cmp(a[name], file, shallow=False), name
    print("Reproduced", len(b), "cross-device and audit tables byte for byte", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=RESULTS)
    opt = cli.add_mutually_exclusive_group()
    opt.add_argument("--full", action="store_true", help="Recompute all reports and projections on CPU")
    opt.add_argument("--publish", action="store_true", help="Write the comparison tables and file digests")
    opt.add_argument("--checksums", action="store_true", help="Check only the release file digests")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    root = args.root.resolve()
    if not __debug__ or root.is_relative_to(BASE.parent.resolve()) or args.jobs < 1:
        cli.error("Enable assertions and use an independent release directory and a positive job count")
    if not args.publish:
        checksums(root)
        if args.checksums:
            return
    if args.full:
        reports.full(root, root / "reports", jobs=args.jobs)
    else:
        reports.validate(root / "reports")
    with TemporaryDirectory(prefix="ada-verify-") as tmp:
        folder = Path(tmp)
        downstream = args.full or args.publish
        regenerate(root, folder, downstream=downstream)
        if args.publish:
            for path in sorted(folder.rglob("*.csv")):
                archive.sync(path, root / "tables" / path.relative_to(folder))
        compare_tables(root, folder, downstream=downstream)
    if args.publish:
        write(root / "sha256.csv", inventory(root))
        checksums(root)


if __name__ == "__main__":
    main()
