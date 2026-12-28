"""Audit CUDA identity, raw records and independent NVML traces using only the standard library."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from . import runtime
from .primary import write

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SOURCE = "c01e91f6fa420fbd8d82456286d7cc938f871fc7"
PROFILE = {"arch": "sm_89", "sms": 142, "threads_per_sm": 1536, "l2_bytes": 100663296,
           "optin_shared_bytes": 101376, "sm_target": 675, "observed_mem_target": 9501}


def logs(root):
    return sorted([*root.glob("transfer/gpu[0-3]/raw/*.jsonl.gz"), *root.glob("merge/*/*.jsonl.gz"),
                   *root.glob("replicas/gpu[0-3]/*/*.jsonl.gz"),
                   *root.glob("attempts/*_preflight/*.jsonl.gz"), *root.glob("diagnostics/*/*.jsonl.gz")])


def meta(tag):
    return str(Path(tag).with_suffix(".json"))


def first(path):
    with gzip.open(path, "rt") as stream:
        return json.loads(next(stream))


def readings(event):
    """All in-process NVML readings, including per-side implementation snapshots."""
    for name in ("hw", "hw_begin"):
        value = event.get(name)
        if isinstance(value, dict) and "sm" in value:
            yield name, value
    for side, value in event.get("snapshots", {}).items():
        if isinstance(value, dict) and "sm" in value:
            yield "snapshots/" + side, value


def pack(root, private):
    """Compact per-job files. Preserve the CSV gzip streams and sidecars byte for byte."""
    names = set()
    for path in logs(root):
        tag = first(path)["board"]["monitor"]
        assert tag.startswith("monitors/GPU-") and ".." not in Path(tag).parts
        names.update((tag, meta(tag)))
    assert names
    dest = root / "monitors.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_STORED) as z:
        for file in sorted(names):
            z.writestr(ZipInfo(file), (private / file).read_bytes())
    dest.with_suffix(".tmp").replace(dest)


def record(path, root, revision=SOURCE):
    name = str(path.relative_to(root))
    n = Counter()
    clock = Counter()
    busy = 0
    duration = -1
    peak = 0
    temperature = 0
    native_children = 0
    with gzip.open(path, "rt") as stream:
        for i, line in enumerate(stream):
            q = json.loads(line)
            if i == 0:
                env = q
            last = q
            n[q["kind"]] += 1
            if q["kind"] == "change" and name.startswith(("merge/radix/functional-", "merge/scaled/tests-")):
                native_children += len(q["cases"])
            if q["kind"] == "project" and name.startswith(("merge/topk/test-", "merge/topk/perf-")):
                native_children += 1
            if q["kind"] == "measurement" and name.startswith("merge/submit/sub-"):
                native_children += 1
            assert duration <= q["s"], (name, duration, q["s"])
            duration = q["s"]
            peak = max(peak, q.get("allocated", 0))
            for _, item in readings(q):
                high = item["util"] >= 95
                runtime.validate(item, active=high)
                busy += high
                clock[item["mem"]] += 1
                temperature = max(temperature, item["temp"])
    assert env["kind"] == "env" and n["env"] == 1 and last["kind"] == "done" and n["done"] == 1, name
    assert duration > 0 and clock and env["gpu"] == runtime.NAME and env["git"] == revision
    gpu = env["board"]
    assert all(gpu[k] == v for k, v in PROFILE.items()), (name, gpu)
    assert gpu["sources"] == runtime.sources(), (name, gpu["sources"])
    assert gpu["monitor"].startswith("monitors/" + gpu["uuid"] + "/")
    if name.startswith("transfer/"):
        assert name.startswith(f'transfer/gpu{gpu["index"]}/')
    return dict(path=name, sha256=sha256(path.read_bytes()).hexdigest(), gpu=gpu["index"], uuid=gpu["uuid"],
                pid=gpu["pid"], monitor=gpu["monitor"], seed=env["seed"], seconds=duration, native_children=native_children,
                peak_allocated=peak, registered_hw=clock.total(), hw_busy=busy,
                hw_memory_mhz=" ".join(map(str, sorted(clock))),
                hw_temp_max=temperature, timing_events=n["time"], checks=n["check"], failed=n["failed"],
                unavailable=n["unavailable"], source_sha=sha256(json.dumps(env["digest"], sort_keys=True).encode()).hexdigest(),
                gpu_name=env["gpu"], total_bytes=gpu["total_bytes"], driver=env["driver"], runtime=env["cuda"],
                toolkit=env["nvcc"], python=env["python"], **PROFILE, **env["packages"])


def monitor(z, tag, linked):
    m = json.loads(z.read(meta(tag)))
    assert m["status"] == 0 and m["monitor"] == tag, (tag, m)
    assert all((r["uuid"], r["gpu"]) == (m["uuid"], m["index"]) for r in linked)
    previous = 0
    observed, active, memory = set(), Counter(), Counter()
    peak_temp = peak_power = max_gap = 0
    session = None
    times = []
    with z.open(tag) as raw, gzip.open(raw, "rt") as f:
        for sample in csv.DictReader(f):
            ns = int(sample["ns"])
            assert sample["uuid"] == m["uuid"] and int(sample["index"]) == m["index"]
            assert ns >= previous and ns <= m["end"]
            if previous:
                max_gap = max(max_gap, ns - previous)
            previous = ns
            times.append(ns)
            pids = list(map(int, sample["pids"].split()))
            if len(times) == 1:
                assert not pids and not sample["session"]
            else:
                if session is None:
                    session = int(sample["session"])
                assert session > 0 and session == int(sample["session"])
            observed.update(pids)
            s = {k: int(sample[k]) for k in ("sm", "gr", "mem", "temp", "other", "util", "flags")}
            high = s["util"] >= 95 and bool(pids)
            runtime.validate(s, active=high)
            memory[s["mem"]] += 1
            if high:
                active[s["mem"]] += 1
            peak_temp = max(peak_temp, s["temp"])
            peak_power = max(peak_power, float(sample["watts"]))
    assert times[0] <= m["start"] <= times[-1] <= m["end"] and len(times) > 1
    wall = (m["end"] - m["start"]) / 1e9
    assert sum(r["seconds"] for r in linked) <= wall + .01
    for r in linked:
        r["pid_observed"] = int(r["pid"] in observed)
    # The guard checks process group ownership live. As a second check,
    # only standalone native harnesses can add non-recording CUDA PIDs.
    children = observed - {r["pid"] for r in linked}
    assert len(children) <= sum(r["native_children"] for r in linked), (tag, children)
    return dict(gpu=m["index"], uuid=m["uuid"], monitor=tag, files=len(linked), start_ns=m["start"],
                session=session, recorded_pids=len(observed - children), child_pids=len(children),
                end_ns=m["end"], seconds=wall, samples=len(times), max_interval_s=round(max_gap / 1e9, 4),
                sm_mhz=runtime.SM_MHZ, gr_mhz=runtime.SM_MHZ, foreign_compute=0,
                all_mem_mhz=" ".join(map(str, sorted(memory))), busy_samples=active.total(),
                busy_mem_mhz=" ".join(map(str, sorted(active))), temp_max=peak_temp, watts_max=peak_power)


def verify(root, dest):
    rows, links = [], defaultdict(list)
    file = root / "revision.txt"
    revision = file.read_text().strip() if file.exists() else SOURCE
    assert re.fullmatch("[a-f0-9]{40}", revision)
    if root.resolve() == RESULTS.resolve():
        assert revision == SOURCE
    for path in logs(root):
        try:
            row = record(path, root, revision)
        except Exception as problem:
            raise ValueError(path) from problem
        rows.append(row)
        links[row["monitor"]].append(row)
    assert rows and {q["gpu"] for q in rows} == set(range(4))
    for col in ("gpu_name", "driver", "runtime", "toolkit", "python", "torch", "triton", "tilelang"):
        assert len({q[col] for q in rows}) == 1, col
    with ZipFile(root / "monitors.zip") as z:
        expected = {name for tag in links for name in (tag, meta(tag))}
        assert len(z.namelist()) == len(expected) and set(z.namelist()) == expected
        traces = [monitor(z, t, links[t]) for t in sorted(links)]
    # The same extracted task may initialize a shared extension on different
    # GPUs. Its process intervals must never overlap, including setup.
    windows = {t["monitor"]: (t["start_ns"], t["end_ns"]) for t in traces}
    extensions = defaultdict(list)
    for row in rows:
        if "/cohort/" in row["path"]:
            task = Path(row["path"]).name.split("-")[0]
            extensions[task].append(windows[row["monitor"]])
    for task, times in extensions.items():
        times.sort()
        assert all(a[1] <= b[0] for a, b in zip(times, times[1:])), task
    summary = []
    for gpu in range(4):
        data = [r for r in rows if r["gpu"] == gpu]
        items = sorted((t for t in traces if t["gpu"] == gpu), key=lambda t: t["start_ns"])
        uid, = {r["uuid"] for r in data}
        assert all(a["end_ns"] <= b["start_ns"] for a, b in zip(items, items[1:]))
        assert all(t["uuid"] == uid for t in items)
        base = data[0]
        summary.append(dict(gpu=gpu, uuid=uid, files=len(data), jobs=len(items),
                            pid_observed=sum(r["pid_observed"] for r in data),
                            **{k: base[k] for k in ("gpu_name", "driver", "runtime", "toolkit", "python",
                                                   "torch", "triton", "tilelang", "total_bytes")}, **PROFILE,
                            samples=sum(r["samples"] for r in items), busy_samples=sum(r["busy_samples"] for r in items),
                            registered_hw=sum(r["registered_hw"] for r in data), hw_busy=sum(r["hw_busy"] for r in data),
                            hw_temp_max=max(r["hw_temp_max"] for r in data),
                            monitor_hours=round(sum(r["seconds"] for r in items) / 3600, 6),
                            logged_hours=round(sum(r["seconds"] for r in data) / 3600, 6),
                            max_interval_s=max(r["max_interval_s"] for r in items),
                            peak_allocated=max(r["peak_allocated"] for r in data),
                            temp_max=max(r["temp_max"] for r in items), watts_max=max(r["watts_max"] for r in items)))
    assert len({r["uuid"] for r in summary}) == 4
    if (root / "host.json").is_file():
        host = json.loads((root / "host.json").read_text())
        assert host["head"] == revision and len(host["boards"]) == 4
        for board in host["boards"]:
            log = summary[int(board["index"])]
            assert log["uuid"] == board["uuid"] and log["gpu_name"] == board["name"]
            assert log["driver"] == board["driver_version"] and log["python"] == host["python"]
            assert all(log[p] == host["libraries"][p] for p in ("torch", "triton", "tilelang"))
    write(dest / "hardware.csv", summary)
    write(dest / "traces.csv", traces)
    write(dest / "records.csv", rows)
    print("Checked", len(rows), "raw files,", len(traces), "sessions,",
          sum(q["samples"] for q in summary), "NVML samples across four physical GPUs")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=RESULTS)
    cli.add_argument("--pack", type=Path, help="Build monitors.zip from the private measurement root")
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    if opt.pack:
        pack(opt.root, opt.pack)
    verify(opt.root, opt.out or opt.root / "tables")
