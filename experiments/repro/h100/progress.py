"""Summarize completed H100 records in the isolated copy, including failures.

Run after sourcing env.sh. A live, unfinished gzip is never counted. Use
--full to recalculate all file and code digests instead of reusing the local
cache. This script does not initialize CUDA or change the measurements.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
from math import fsum
import os
from pathlib import Path
import shutil
import sys

from experiments.merge.audit import analyze, summary
from experiments.merge.build import RESULTS
from experiments.merge.prepare import ROOT
from comparison import cohort
import cutoff

REPO = Path(__file__).resolve().parents[3]
RUN = Path(os.environ["STUDY_RUN"]).resolve()
ARCHIVE = REPO / "experiments/results/NVIDIA_H100_PCIe/merge"


@contextmanager
def snapshot_lock(*, write=False):
    """Serialize audit refreshes and keep inventory and raw files in sync during a copy."""
    folder = RUN / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "snapshot.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        yield


def atomic(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(data)
    tmp.replace(path)


def write(path, rows):
    from io import StringIO
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, out.getvalue())


def supplement_clocks(dest):
    """Legacy and pilot telemetry is separate from the main-study sample count."""
    report = []
    for study in ("legacy", "pilot"):
        folder = RUN / "logs" / study / "clocks"
        for path in sorted(folder.glob("*.csv")):
            lines = path.read_text().splitlines(keepends=True)
            if lines and not lines[-1].endswith("\n"):
                lines.pop()  # the current process may still be writing
            data = list(csv.DictReader(lines))
            if not data:
                continue
            stamp = [int(r["unix_ns"]) for r in data]
            alerts = sum((r["graphics_mhz"], r["sm_mhz"], r["memory_mhz"]) !=
                         ("825", "825", "1593") for r in data)
            item = dict(study=study, job=study + "-" + path.stem.rsplit(".", 1)[0],
                        log=path.with_suffix(".log").name, n=len(data), clock_alerts=alerts,
                        first_ns=stamp[0], last_ns=stamp[-1],
                        max_gap_s=round(max((b-a for a,b in zip(stamp,stamp[1:])), default=0)/1e9, 3))
            for key in ("graphics_mhz", "sm_mhz", "memory_mhz", "power_mw", "temp_c"):
                values = [int(r[key]) for r in data]
                item[key + "_min"] = min(values)
                item[key + "_max"] = max(values)
            report.append(item)
    if report:
        write(dest / "supplement_clocks.csv", report)
    return {name: dict(logs=len(rows), samples=sum(r["n"] for r in rows),
                       clock_alerts=sum(r["clock_alerts"] for r in rows))
            for name in ("legacy", "pilot") if (rows := [r for r in report if r["study"] == name])}


def commands(dest, limit):
    """Count process exits separately from raw files, arms and valid observations."""
    journal = RUN / "state/events.jsonl"
    if not journal.exists():
        return {}
    records = {}
    for study in ("initial", "following", "legacy", "pilot"):
        plan = RUN / "logs" / f"plan-{study}.txt"
        if not plan.exists():
            continue
        for line in plan.read_text().splitlines():
            name, _ = line.split(" ", 1)
            if study in ("legacy", "pilot"):
                name = study + "-" + name
            assert name not in records, name
            records[name] = dict(study=study, job=name, phase="pending", attempts=0, utc="",
                                 log="", seconds="", reason="")
    if not records:
        return {}
    series = []
    for line in journal.read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        row = json.loads(line)
        if row["job"] not in records:
            continue
        if row["job"] == "0810-family-family" or series:
            series.append(line)
        item = records[row["job"]]
        item["attempts"] += int(row["phase"] == "begin")
        if "log" in row:
            item["log"] = row["log"]
        item.update(phase=row["phase"], utc=row["utc"], seconds=row.get("seconds", ""),
                    reason=row.get("reason", row.get("code", "")))
    if limit:
        # Preserve the raw launch journal. Skips never produce an attempt or .ok marker.
        order = [name for name, r in records.items() if r["study"] == "following"]
        assert cutoff.decision(order, limit["utc"]) == limit
        for ident in limit["skipped"]:
            item = records[ident]
            assert item["phase"] == "pending" and not item["attempts"], ident
            assert not (RUN / "state" / (ident + ".ok")).exists(), ident
            item.update(phase="skipped", utc=limit["utc"], reason=limit["reason"])
        if series:
            atomic(dest / "through_coat.jsonl", "".join(series))
    write(dest / "commands.csv", list(records.values()))
    counts = defaultdict(Counter)
    for item in records.values():
        counts[item["study"]][item["phase"]] += 1
    return counts


def workers(dest, completed, active):
    """These two top-level commands each launch a sequence of child processes."""
    from experiments.merge.execute import ALL
    from experiments.merge.extras import JOBS

    def records(path):
        if path.is_file():
            for line in path.read_text().splitlines(keepends=True):
                if line.endswith("\n"):
                    t = json.loads(line)
                    if not t["smoke"]:
                        yield (t["study"], t["name"], t["run"]), t

    plan = {}
    for group, pairs in (("models", list(ALL)), ("extras", [(k, n) for k in JOBS for n in JOBS[k]])):
        for k, n in pairs:
            for r in range(3):
                plan[k, n, r] = group
    design = REPO / "experiments/merge/results/attempts.jsonl"
    # One A100 worker had a second attempt. The original order uses the first occurrence.
    order = list(dict.fromkeys(k for k, t in records(design)))
    assert set(order) == plan.keys() and len(order) == 228
    attempts = defaultdict(list)
    extra_attempts = []
    for k, t in records(RESULTS / "attempts.jsonl"):
        assert k in plan, k
        attempts[k].append(t)
        if plan[k] == "extras":
            extra_attempts.append(t)
    if extra_attempts:
        atomic(dest / "extras_attempts.jsonl", "".join(json.dumps(t) + "\n" for t in extra_attempts))
    observed = Counter()
    positions = {}
    for k in attempts:
        observed[plan[k]] += 1
        positions[k] = observed[plan[k]]
    open_files = {t["file"] for t in active}
    rows, expected = [], Counter()
    counts = defaultdict(Counter)
    for k in order:
        study, name, r = k
        group = plan[k]
        expected[group] += 1
        key = f"{study}/{name}-{r}"
        history = attempts[k]
        last = history[-1] if history else {}
        if key in open_files:
            state = "open"
        elif history and (last.get("exit") != 0 or "error" in last):
            state = "error"
        elif key in completed:
            state = "complete"
        else:
            state = "check_file" if history else "pending"
        counts[group][state] += 1
        if k in positions and positions[k] != expected[group]:
            counts[group]["order_differences"] += 1
        rows.append(dict(group=group, file=key, run=r, state=state, expected_position=expected[group],
                         first_position=positions.get(k, ""), attempts=len(history), start=last.get("start", ""),
                         elapsed_s=last.get("elapsed_s", ""), exit=last.get("exit", ""),
                         errors=json.dumps([t["error"] for t in history if "error" in t])))
    write(dest / "workers.csv", rows)
    return counts


def snapshot(dest, rows, full):
    """Publish complete gzip files, leaving measuring processes and old data alone."""
    archive = ARCHIVE / "audit"
    archive.mkdir(exist_ok=True, parents=True)
    sums = []
    for row in rows:
        rel = Path(row["arm"]) / (row["job"] + ".jsonl.gz")
        output = ARCHIVE / "results" / rel
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_name(f".{output.name}.{os.getpid()}")
            try:
                shutil.copyfile(RESULTS / rel, tmp)
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != row["file_sha"]:
                    raise ValueError(f"Source changed during copy: {rel}")
                os.link(tmp, output)
            finally:
                tmp.unlink(missing_ok=True)
        elif full or output.stat().st_size != (RESULTS / rel).stat().st_size:
            if hashlib.sha256(output.read_bytes()).hexdigest() != row["file_sha"]:
                raise ValueError(f"Archive conflicts with live data: {rel}")
        sums.append(f'{row["file_sha"]}  results/{rel}\n')
    for filename in ("inventory.csv", "hardware.csv", "coverage.csv", "validity.csv", "cohort.csv", "commands.csv",
                     "workers.csv", "supplement_clocks.csv", "remaining.txt", "progress.json", cutoff.MARKER,
                     "through_coat.jsonl", "extras_attempts.jsonl"):
        if (dest / filename).exists():
            content = (dest / filename).read_text()
            atomic(archive / filename, content)
            sums.append(f"{hashlib.sha256(content.encode()).hexdigest()}  audit/{filename}\n")
    atomic(ARCHIVE / "SHA256SUMS", "".join(sums))


def scope(dest, targets, new, a100, skipped):
    """Separate verified incompatibilities from unfinished work, without estimating an ETA."""
    incompatible = set()
    evidence = dest / "residency_preflight.csv"
    manifest = ARCHIVE / "RESIDENCY_SHA256SUMS"
    if evidence.is_file() and manifest.is_file():
        check = hashlib.sha256(evidence.read_bytes()).hexdigest() + "  audit/residency_preflight.csv"
        assert check in manifest.read_text().splitlines()
        assert evidence.read_bytes() == (ARCHIVE / "audit" / evidence.name).read_bytes()
        with evidence.open() as f:
            panels = list(csv.DictReader(f))
        assert len(panels) == 4 and all(p["decision"] == "incompatible" and p["blocked_runs"] == "3"
                                        for p in panels)
        incompatible = {f'residency/{p["group"]}-{i}' for p in panels for i in range(3)}
        assert len(incompatible) == 12 and incompatible <= targets and not incompatible.intersection(new)
    matched = targets.intersection(new)
    outstanding = targets - matched - incompatible - skipped
    assert len(targets) == len(matched) + len(outstanding) + len(incompatible) + len(skipped)

    def reference_seconds(keys):
        return round(fsum(float(a100[k]["duration_s"]) for k in keys), 3)

    return dict(incompatible=sorted(incompatible), skipped_by_request=sorted(skipped),
                target=len(targets) - len(incompatible) - len(skipped),
                matched=len(matched), outstanding=len(outstanding),
                matched_a100_s=reference_seconds(matched), outstanding_a100_s=reference_seconds(outstanding),
                matched_h100_s=round(fsum(new[k]["row"]["duration_s"] for k in matched), 3))


def review(path, baseline):
    entry = analyze(path, RESULTS)
    if entry["gpu"] != "NVIDIA H100 PCIe":
        raise ValueError("Unexpected device")
    name = entry["arm"] + "/" + entry["job"]
    reference = baseline.get(name)
    flags = []
    if entry["sm_min"] != 825 or entry["sm_max"] != 825:
        flags.append("sm")
    if entry["mem_min"] != 1593 or entry["mem_max"] != 1593:
        flags.append("memory")
    if entry["others"]:
        flags.append("competitor")
    if reference:
        for field in ("seed", "torch", "triton", "tilelang", "cuda", "nvcc", "driver", "python"):
            if str(entry[field]) != reference[field]:
                flags.append(field)
    entry.update(in_a100=int(bool(reference)), review=" ".join(flags))
    return entry


def failed_preparation(path, key):
    """Recognize only the archived, untimed NF4 setup with an explicit failed exit."""
    if key != "bnb_scope/1949-smol17-0":
        return None
    attempt = ARCHIVE / "attempts/bnb_packing"
    evidence = attempt / "attempt-2" / path.name
    if not evidence.is_file() or path.stat().st_size != evidence.stat().st_size:
        return None
    contents = evidence.read_bytes()
    sha = hashlib.sha256(contents).hexdigest()
    if path.read_bytes() != contents:
        return None
    assert f"{sha}  attempt-2/{path.name}" in (attempt / "SHA256SUMS").read_text().splitlines()
    assert [json.loads(s)["kind"] for s in gzip.decompress(contents).splitlines()] == ["env", "configuration"]
    failures = json.loads((attempt / "failures.json").read_text())
    assert len(failures) == 2 and all(t["name"] == "1949-smol17" and t["run"] == 0 and t["exit"] == 1
                                      for t in failures)
    return dict(file=key, evidence=str(evidence.relative_to(ARCHIVE)), reason="NF4 codebook equality failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--snapshot", action="store_true",
                        help="Copy verified raw logs and the current audit to the H100 results tree")
    args = parser.parse_args()
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO:
        raise SystemExit("Source the H100 copy environment with Python assertions enabled")
    dest = RUN / "audit"
    dest.mkdir(exist_ok=True)
    inventory = REPO / "experiments/merge/results/tables/inventory.csv"
    with inventory.open() as f:
        a100 = {x["arm"] + "/" + x["job"]: x for x in csv.DictReader(f)}
    omit = {k for k in a100 if k.startswith("initial_native/") or k in ("history/1174-0", "preflight/1174-0")}
    assert len(a100) == 2232 and len(omit) == 8
    targets = a100.keys() - omit
    marker = RUN / "state" / cutoff.MARKER
    limit = cutoff.read(marker)
    if limit:
        atomic(dest / cutoff.MARKER, marker.read_text())
    else:
        assert not (dest / cutoff.MARKER).exists(), "Missing CoaT cutoff in recording state"
    skipped = cutoff.excluded_files(targets, limit)
    cache = dest / "cache.json"
    previous = json.loads(cache.read_text()) if not args.full and cache.exists() else {}
    groups = defaultdict(list)
    new, issues, active, failures = {}, {}, [], []
    for path in sorted(RESULTS.rglob("*.jsonl.gz")):
        key = str(path.relative_to(RESULTS)).removesuffix(".jsonl.gz")
        if failure := failed_preparation(path, key):
            failures.append(failure)
            continue
        stat = path.stat()
        if not stat.st_size:
            active.append({"file": key, "reason": "empty gzip stream"})
            continue
        meta = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
        if previous.get(key, {}).get("meta") == meta:
            entry = previous[key]["row"]
        else:
            try:
                entry = review(path, a100)
            except (EOFError, gzip.BadGzipFile, json.JSONDecodeError) as exc:
                active.append({"file": key, "reason": str(exc)})
                continue
            except (AssertionError, KeyError, ValueError, IndexError) as exc:
                issues[key] = repr(exc)
                continue
        new[key] = dict(meta=meta, row=entry)
        groups[entry["arm"]].append(entry)
        if entry["review"]:
            issues[key] = entry["review"]
    atomic(cache, json.dumps(new))
    rows = [item["row"] for item in new.values()]
    validity = []
    for key, item in new.items():
        if key not in targets:
            continue
        h, a = item["row"], a100[key]
        values = dict(file=key)
        diff = []
        for field in ("n_times", "n_checks", "n_failed", "n_invalid"):
            values["a100_" + field] = int(a[field])
            values["h100_" + field] = h[field]
            if int(a[field]) != h[field]:
                diff.append(field)
        validity.append(dict(**values, differences=" ".join(diff)))
    if rows:
        write(dest / "inventory.csv", rows)
        write(dest / "hardware.csv", [summary(k, v) for k, v in groups.items()] + [summary("all", rows)])
    if validity:
        write(dest / "validity.csv", validity)
    expected = Counter(a100[key]["arm"] for key in targets)
    covered = Counter(a100[key]["arm"] for key in new.keys() & targets)
    measurement = scope(dest, targets, new, a100, skipped)
    blocked = Counter(a100[key]["arm"] for key in measurement["incompatible"])
    excluded = Counter(a100[key]["arm"] for key in skipped)
    write(dest / "coverage.csv", [dict(arm=k, target=v, matched=covered[k], recorded=len(groups[k]),
                                       in_scope=v-blocked[k]-excluded[k], incompatible=blocked[k],
                                       skipped_by_request=excluded[k])
                                  for k, v in sorted(expected.items())])
    missing = sorted(targets - new.keys() - skipped - set(measurement["incompatible"]))
    assert len(missing) == measurement["outstanding"]
    atomic(dest / "remaining.txt", "".join(k + "\n" for k in missing))
    released = cohort(RESULTS, rows)
    if released:
        write(dest / "cohort.csv", released)
    release_status = dict(inputs=len(released),
                          pairs=sum(r["h100_pairs"] for r in released),
                          checks=sum(r["h100_checks"] for r in released),
                          mismatched=sum(not (r["same_schedule"] and r["same_count"]) for r in released))
    status = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  eligible_a100_files=len(targets), matched=measurement["matched"],
                  measurement_scope=measurement,
                  extra_h100_files=sorted(new.keys() - targets), excluded=sorted(omit),
                  complete_files=len(rows), arms=sum(bool(v) for v in groups.values()),
                  time_rows=sum(r["n_times"] for r in rows), invalid_rows=sum(r["n_invalid"] for r in rows),
                  failed_rows=sum(r["n_failed"] for r in rows), samples_hw=sum(r["n_hw"] for r in rows),
                  a100_invalid_in_matching_files=sum(v["a100_n_invalid"] for v in validity),
                  files_with_count_changes=sum(bool(v["differences"]) for v in validity),
                  cohort=release_status, commands=commands(dest, limit), supplement_clocks=supplement_clocks(dest),
                  workers=workers(dest, new, active), failed_preparations=failures,
                  open_or_truncated=active, review=issues)
    atomic(dest / "progress.json", json.dumps(status, indent=2) + "\n")
    if args.snapshot:
        snapshot(dest, rows, args.full)
    print(json.dumps(status))
    if issues:
        sys.exit(1)


if __name__ == "__main__":
    with snapshot_lock(write=True):
        main()
