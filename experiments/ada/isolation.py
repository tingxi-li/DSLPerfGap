"""Conservatively exclude whole dispatches during observed outside GPU work on the host.

A board-local guard already stops on any foreign process. During a shared-host
incident we also replay complete, individually clean sessions on the other
boards. Determine the affected set solely from timestamps, before reading
timings. Retain each displaced stream under history, outside all estimators.
"""
from collections import defaultdict
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
from zipfile import ZipFile

from . import audit, recovery
from .primary import read, write

NAME = "host-overlap"


def events(folder):
    """Return last uncontended to first foreign sample boundaries, in ns."""
    stopped, points = [], []
    for path in sorted(folder.glob("*/incident.json")):
        e = json.loads(path.read_text())
        why = e["reason"]
        if why not in ("busy_before_launch", "foreign_compute", "memory_clock", "power_cap"):
            continue
        rows = recovery.samples(path.parent / "trace.csv.gz")
        last = rows[-1]
        assert why == recovery.reason(last)
        gpu, ns = e["gpu"], int(last["ns"])
        pids = set(last["pids"].split())
        if why in ("memory_clock", "power_cap"):
            assert not int(last["other"])
            stopped.append((gpu, ns, pids))
            continue
        assert int(last["other"]) > 0
        if why == "busy_before_launch":
            # A just-killed child may still be visible for a fraction of
            # a second. Its own run and this failed start remain rejected.
            if pids and any(gpu == g and 0 < ns - t < 10**9 and pids <= known for g, t, known in stopped):
                continue
            start = ns
        else:
            assert len(rows) > 1 and not int(rows[-2]["other"])
            start = int(rows[-2]["ns"])
        points.append((start, ns, gpu, why))
    return points


def windows(points, clear):
    """Use the next clean guard's first sample on each board, merging overlaps."""
    intervals = []
    for start, t, gpu, why in points:
        ends = [ns for ns in clear[gpu] if ns > t]
        if not ends:
            raise ValueError(f"No subsequent free guard sample for GPU {gpu} after {t}")
        intervals.append((start, min(ends), gpu, why))
    spans = []
    for start, end, gpu, why in sorted(intervals):
        if not spans or start > spans[-1]["end_ns"]:
            spans.append(dict(start_ns=start, end_ns=end, devices=set(), busy_before_launch=0, foreign_compute=0))
        s = spans[-1]
        s["end_ns"] = max(end, s["end_ns"])
        s["devices"].add(gpu)
        s[why] += 1
    for i, s in enumerate(spans, 1):
        s["devices"] = " ".join(map(str, sorted(s["devices"])))
        s["window"] = i
    return spans


def overlap(start, end, spans):
    assert start < end
    return [s["window"] for s in spans if start < s["end_ns"] and end > s["start_ns"]]


def free_start(file):
    with gzip.open(file, "rt") as stream:
        first = next(csv.DictReader(stream))
    assert not first["pids"] and not first["session"] and not recovery.reason(first)
    return int(first["index"]), int(first["ns"])


def outputs(folder):
    """Displaced originals only. Never enumerate the device mirror under links/."""
    return sorted([*folder.glob("merge/*/*.jsonl.gz"), *folder.glob("replicas/gpu[0-3]/*/*.jsonl.gz")])


def locations(folder, name):
    assert not name.is_absolute() and ".." not in name.parts
    assert name.parts[0] in ("merge", "replicas")
    mirror = name.relative_to("merge") if name.parts[0] == "merge" else name
    return folder / name, folder / "links" / mirror


def preserve(private, out, *, partial=False):
    from .archive import sync
    # The supplemental all-board observer was started after the two incidents.
    # It continues across guard boundaries, until the last queue exits.
    if not partial and (private / "log/hostcheck").exists():
        folder = out / "history/host-watch"
        sync(private / "watch-shared", folder / "observer.txt")
        sync(private / "log/hostcheck", folder / "events.log")
    source = private / "attempts" / NAME
    for folder in sorted(source.glob("*")):
        dest = out / "history" / NAME / folder.name
        files = outputs(folder)
        assert files, folder
        for p in files:
            name = p.relative_to(folder)
            assert p.samefile(locations(folder, name)[1])
            label = audit.first(p)["board"]["monitor"]
            assert folder.name == Path(label).name.split(".")[0]
            sync(p, dest / name)
        sync(private / label, dest / "trace.csv.gz")
        sync(private / audit.meta(label), dest / "controller.json")


class Displaced:
    """Provide the monitor reader with the exact gzip stream and exit sidecar."""
    def __init__(self, folder, tag):
        self.files = {tag: folder / "trace.csv.gz", audit.meta(tag): folder / "controller.json"}

    def open(self, name):
        return self.files[name].open("rb")

    def read(self, name):
        return self.files[name].read_bytes()


def clean_observation(lines):
    """Audit the *additional* quiet-period evidence, never substitute it for a guard.

    The observer emits state changes immediately, heartbeats every five
    minutes, and a total on clean exit. Any new OUTSIDE event needs review
    even if it occurred between guards and hence has no incident record.
    """
    rows = []
    for line in lines:
        ns, utc, event = line.strip().split(" ", 2)
        ns = int(ns)
        assert abs(datetime.fromisoformat(utc).timestamp() - ns / 1e9) < 1
        assert utc.endswith("Z") and (not rows or rows[-1][0] < ns)
        rows.append((ns, event))
    assert len(rows) >= 3 and rows[0][1] == "Guard boundary watch started"
    previous = 0
    for ns, event in rows[1:-1]:
        match = re.fullmatch(r"scans=(\d+) outsiders=0", event)
        assert match, (ns, event)
        assert int(match[1]) > previous
        previous = int(match[1])
    last = re.fullmatch(r"Complete scans=(\d+)", rows[-1][1])
    assert last and int(last[1]) >= previous
    begin, end = rows[0][0], rows[-1][0]
    max_gap = max(b[0] - a[0] for a, b in zip(rows, rows[1:]))
    return dict(start_ns=begin, end_ns=end, scans=int(last[1]), heartbeats=len(rows) - 2,
                largest_heartbeat_gap_ns=max_gap, outside_events=0)


def coverage(summary, traces):
    """Report exactly which accepted jobs also ran under the extra all-board observer."""
    begin, end = summary["start_ns"], summary["end_ns"]
    before = partial = full = 0
    last = 0
    for trace in traces:
        start, stop = int(trace["start_ns"]), int(trace["end_ns"])
        assert start < stop <= end, "All-board observation ended before the queue drained"
        last = max(last, stop)
        if stop <= begin:
            before += 1
        elif start < begin:
            partial += 1
        else:
            full += 1
    assert last > begin
    return dict(sessions_before=before, sessions_partial=partial, sessions_full=full, last_end_ns=last)


def replay_links(root, traces, spans, displaced, archive):
    """One row per excluded attempt and output, including repeated exclusions of the same path."""
    active = {t["monitor"]: t for t in traces}
    assert len(active) == len(traces)
    rows = []

    def add(info, path, kind, source):
        before = info["monitor"]
        windows_hit = overlap(info["start"], info["end"], spans)
        assert windows_hit and before not in active
        env = audit.first(path)
        after = env["board"]["monitor"]
        trace = active[after]
        exact = json.loads(archive.read(audit.meta(after)))
        assert exact["command"] == info["command"] and exact["start"] > info["end"]
        assert info["uuid"] == env["board"]["uuid"] == trace["uuid"]
        assert int(trace["foreign_compute"]) == 0 and info["index"] == int(trace["gpu"])
        # A job stopped during framework startup may have no output yet.
        if source.exists():
            original = audit.first(source)
            assert original["board"]["monitor"] == before
            assert original["digest"] == env["digest"] and original["seed"] == env["seed"]
        rows.append(dict(windows=" ".join(map(str, windows_hit)), gpu=info["index"], uuid=info["uuid"],
                         path=str(path.relative_to(root)), reason=kind, start_ns=info["start"], end_ns=info["end"],
                         excluded=before, had_output=int(source.exists()), replacement=after, seed=env["seed"],
                         **{"replacement_" + k: trace[k] for k in ("start_ns", "end_ns", "samples", "busy_samples",
                                                                   "sm_mhz", "gr_mhz", "busy_mem_mhz", "foreign_compute")}))

    for incident in sorted(root.glob("history/interrupted/*/incident.json")):
        e = json.loads(incident.read_text())
        if e["reason"] == "foreign_compute":
            info = json.loads((incident.parent / "controller.json").read_text())
            assert info["monitor"] == e["monitor"]
            for file in e["files"]:
                add(info, recovery.replacement(root, file), e["reason"], incident.parent / (file + ".partial"))
    for folder, info in displaced.values():
        for file in outputs(folder):
            add(info, root / file.relative_to(folder), "host_overlap", file)
    assert len({r["excluded"] for r in rows if r["reason"] == "foreign_compute"}) == sum(
        s["foreign_compute"] for s in spans)
    assert len(rows) == len({(r["excluded"], r["path"]) for r in rows})
    return sorted(rows, key=lambda r: (r["start_ns"], r["path"]))


def verify(root, out):
    observation = root / "history/host-watch"
    traces = read(out / "traces.csv")
    if observation.is_dir():
        assert (observation / "observer.txt").stat().st_size > 0
        summary = clean_observation((observation / "events.log").read_text().splitlines())
        summary.update(coverage(summary, traces))
        write(out / "host_watch.csv", [summary])
    entries = events(root / "history/interrupted")
    history = root / "history" / NAME
    if not entries:
        assert not history.exists()
        return
    clear = defaultdict(list)
    displaced = {}
    for d in sorted(history.glob("*")):
        info = json.loads((d / "controller.json").read_text())
        tag = info["monitor"]
        assert tag not in displaced and d.name == Path(tag).name.split(".")[0]
        assert outputs(d) and info["status"] == 0
        gpu, ns = free_start(d / "trace.csv.gz")
        assert gpu == info["index"]
        clear[gpu].append(ns)
        displaced[tag] = (d, info)
    with ZipFile(root / "monitors.zip") as z:
        assert set(displaced).isdisjoint(z.namelist())
        earliest = min(t for _, t, _, _ in entries)
        for t in traces:
            if int(t["start_ns"]) <= earliest:
                continue
            with z.open(t["monitor"]) as stream:
                gpu, ns = free_start(stream)
            assert gpu == int(t["gpu"])
            clear[gpu].append(ns)
        spans = windows(entries, clear)
        # Check every active file, including RQ2 and the independent replicas.
        for t in traces:
            assert not overlap(int(t["start_ns"]), int(t["end_ns"]), spans), t["monitor"]
        rows = []
        for tag, (d, info) in displaced.items():
            hit = overlap(info["start"], info["end"], spans)
            assert hit, tag
            files = outputs(d)
            assert files
            records = [audit.record(p, d, (root / "revision.txt").read_text().strip()) for p in files]
            old = audit.monitor(Displaced(d, tag), tag, records)
            for r in records:
                assert r["monitor"] == tag
                new = audit.first(root / r["path"])
                label = new["board"]["monitor"]
                active = json.loads(z.read(audit.meta(label)))
                assert active["start"] > info["end"] and active["command"] == info["command"]
                assert new["board"]["uuid"] == info["uuid"] and new["seed"] == r["seed"]
                assert new["digest"] == audit.first(d / r["path"])["digest"]
                rows.append(dict(windows=" ".join(map(str, hit)), path=r["path"], gpu=info["index"],
                                 uuid=info["uuid"], monitor=tag, sha256=r["sha256"], samples=old["samples"],
                                 start_ns=info["start"], end_ns=info["end"], member_seed=r["seed"],
                                 replacement=label, replacement_start_ns=active["start"]))
        links = replay_links(root, traces, spans, displaced, z)
    write(out / "host_windows.csv", spans)
    if links:
        write(out / "host_replays.csv", links)
    if rows:
        write(out / "host_overlap.csv", rows)
    print("Host-wide exclusion verified for", len(spans), "windows and", len(rows), "displaced outputs")

def scan(private):
    """Find candidate dispatches using local guard records, before publication."""
    entries = events(private / "attempts/interrupted")
    if not entries:
        return [], {}
    earliest = min(t for _, t, _, _ in entries)
    clear, controllers = defaultdict(list), {}
    for p in sorted(private.glob("monitors/GPU-*/*.csv.gz")):
        if not p.with_suffix(".json").exists():
            # During a live audit only an actively supervised guard can
            # establish that a board has become available again.
            pid = p.name.split("-")[1].split(".")[0]
            try:
                args = Path("/proc", pid, "cmdline").read_bytes().split(b"\x00")
            except FileNotFoundError:
                continue
            if b"experiments.ada.guard" not in args:
                continue
        else:
            record = json.loads(p.with_suffix(".json").read_text())
            if record["status"] or record["end"] < earliest:
                continue
            assert private / record["monitor"] == p
            controllers[record["monitor"]] = record
        gpu, ns = free_start(p)
        clear[gpu].append(ns)
    spans = windows(entries, clear)
    return spans, {k: c for k, c in controllers.items() if overlap(c["start"], c["end"], spans)}


def quarantine(private, gpu, *, move=False):
    """Move completed controls, suites and board repeats with their device links.

    Run this in a staged tree, with the selected board's dispatcher idle.
    Primary and transfer studies have separate schedules. Unexpected
    measurements on those schedules stop this helper for manual review.
    """
    from . import archive, dispatch, replicas
    assert __debug__ and private == Path(__file__).resolve().parents[3]
    spans, controllers = scan(private)
    print("Observed intervals", spans)
    source = private / "source/experiments/merge/results"
    folder = private / "attempts" / NAME
    jobs = {}
    schedule = [*dispatch.secondary(), *dispatch.suites(), *replicas.plan(gpu, private)]
    for job in schedule:
        for path in job.paths:
            assert path not in jobs
            jobs[path] = job
    labels = {tag for tag, c in controllers.items() if c["index"] == gpu}
    assigned = archive.schedule(private)
    candidates = {}
    for old in folder.glob("*"):
        for p in outputs(old):
            labels.discard(audit.first(p)["board"]["monitor"])
    repeat = private / "replicas" / f"gpu{gpu}"
    for p in sorted([*source.glob("*/*.jsonl.gz"), *repeat.glob("*/*.jsonl.gz")]):
        if p.stat().st_nlink < 2:
            continue
        tag = audit.first(p)["board"]["monitor"]
        if tag not in labels:
            continue
        assert p in jobs, p
        job = jobs[p]
        candidates[job] = tag
        archive.confirm(p, private, gpu)
        if not p.is_relative_to(repeat):
            assert assigned[str(p.relative_to(source))]["gpu"] == str(gpu)
    assert set(candidates.values()) == labels, labels - set(candidates.values())
    moves = []
    for job, tag in candidates.items():
        c = controllers[tag]
        command = list(job.command)
        if job.gate is not None and job.series in ("B", "D", "F"):
            from experiments.merge.fg_bench import probe_status
            dispatch.check(job.gate, gpu)
            cases = probe_status(job.gate.parent, int(job.name))
            assert cases, job.key
            command.extend(["--cases", *map(str, cases)])
        assert command == c["command"], job.key
        for p in job.paths:
            dispatch.check(p, gpu)
            assert audit.first(p)["board"]["monitor"] == tag
            mirror = private / "by-device" / c["uuid"] / p.relative_to(private)
            assert p.samefile(mirror)
            dest = folder / Path(tag).name.split(".")[0]
            name = p.relative_to(private) if p.is_relative_to(repeat) else Path("merge") / p.relative_to(source)
            archived, link = locations(dest, name)
            moves.extend([(p, archived), (mirror, link)])
            print("GPU", gpu, name, tag)
    assert all(src.exists() and not dest.exists() for src, dest in moves)
    if move:
        for src, dest in moves:
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
    return [job for job in schedule if job in candidates]


if __name__ == "__main__":
    from argparse import ArgumentParser
    import os

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, choices=range(4))
    parser.add_argument("--quarantine", action="store_true", help="Preserve overlapping dispatches outside active results")
    args = parser.parse_args()
    quarantine(Path(os.environ["ADA_ROOT"]).resolve(), args.gpu, move=args.quarantine)

