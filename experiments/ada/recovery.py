"""Retain guard interruptions and document early failures during setup."""
import csv
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import time
import zlib

from . import audit, runtime
from .primary import BASE, read, write

# SHA-256 over little-endian FP32 entries of the fixed NF4 table in the four
# pinned bitsandbytes/functional.py files. No observations are used to set it.
NF4 = "8501941daa1b8a90ad1bbfeb632e5101b5dddbc4bb52d6e55abcfd777e60c06a"


class Stopped(RuntimeError):
    """Only raised when the guard blocked or interrupted the entire task."""


def wait_until_idle(busy, gpu):
    """Keep a pending measurement out of the GPU queue during unrelated work."""
    if not busy():
        return
    print(f"GPU {gpu} is in use. Waiting for a free compute slot", flush=True)
    clear = 0
    while clear < 2:
        time.sleep(3)
        clear = 0 if busy() else clear + 1
    print(f"GPU {gpu} is free. Rechecking under the measurement guard", flush=True)


def wait_for_board(gpu):
    # The guard takes a separate sample after acquiring the device lock.
    # Keep this wait outside the timing process and all NVML session intervals.
    import pynvml as nv
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByIndex(gpu)
        wait_until_idle(lambda: nv.nvmlDeviceGetComputeRunningProcesses(device), gpu)
    finally:
        nv.nvmlShutdown()


def reason(item):
    high = int(item["util"]) >= 95 and bool(item["pids"])
    values = {k: int(item[k]) for k in ("sm", "gr", "mem", "temp", "other", "flags")}
    try:
        runtime.validate(values, active=high)
    except RuntimeError:
        if values["flags"] == 0x4:
            # NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP. Only a sole power cap
            # can take this recovery path. The rejected trace stays excluded.
            runtime.validate(dict(values, flags=0), active=high)
            if item["session"]:
                return "power_cap"
            if not item["pids"]:
                return "power_cap_before_launch"
        if not item["session"] and values["other"] and not values["flags"]:
            return "busy_before_launch"
        if item["session"] and 0 < values["other"] <= len(item["pids"].split()) and not values["flags"]:
            runtime.validate(dict(values, other=0), active=high)
            return "foreign_compute"
        if (item["session"] and high and values["mem"] == 9500 and
                not values["other"] and not values["flags"]):
            runtime.validate(dict(values, mem=runtime.MEM_MHZ), active=True)
            return "memory_clock"
        raise
    return ""


def samples(path):
    with gzip.open(path, "rt") as stream:
        return list(csv.DictReader(stream))


def interrupted_monitor(folder, event):
    """Read the flushed prefix of a killed monitor, exclusively as discarded evidence.

    Missing gzip trailers and controller exit codes are errors for every active
    result. Never repair the original stream or extrapolate the missing samples.
    """
    obs = json.loads((folder / "observation.json").read_text())
    assert all(obs[k] == event[k] for k in ("monitor", "gpu", "uuid"))
    assert event["status"] is None and not (folder / "controller.json").exists()
    assert obs.get("already_exited", False) != obs.get("orphaned", False)
    log = (folder / "console.log").read_text(errors="replace").splitlines()
    assert log[0] == f'GPU {obs["gpu"]} {obs["uuid"]} monitor={obs["monitor"]}'
    compressed = (folder / "trace.csv.gz").read_bytes()
    decoder = zlib.decompressobj(wbits=31)
    prefix = decoder.decompress(compressed)
    assert not decoder.eof and not decoder.unused_data
    assert compressed.endswith(b"\x00\x00\xff\xff") and prefix.endswith(b"\n")
    points = list(csv.DictReader(prefix.decode().splitlines()))
    assert len(points) > 1 and not points[0]["session"]
    assert all(int(p["session"]) == obs["sid"] for p in points[1:])
    assert all(int(a["ns"]) < int(b["ns"]) for a, b in zip(points, points[1:]))
    assert max(int(points[-1]["ns"]), obs["trace_last_write"]) < obs["observed"]
    assert all(not reason(p) for p in points)
    discarded = set(folder.glob("source/**/*.partial"))
    assert discarded and discarded <= {folder / (name + ".partial") for name in event["files"]}
    for file in discarded:
        board = audit.first(file)["board"]
        assert board["monitor"] == obs["monitor"] and board["uuid"] == obs["uuid"]
    return points, obs["observed"]


def quarantine(root, job, gpu, console):
    """Accept only guard errors with the corresponding independent NVML evidence.

    A failed program, an ordinary numerical failure or a valid session cannot
    enter this path. All outputs of a multi-process controller stay together.
    """
    lines = console.read_text(errors="replace").splitlines()
    if not lines or not lines[0].startswith(f"GPU {gpu} GPU-") or "monitor=" not in lines[0]:
        return False
    if "RuntimeError: Unexpected memory clock" not in lines[-1] and "RuntimeError: Unsafe or contended" not in lines[-1]:
        return False
    label = lines[0].split("monitor=", 1)[1]
    trace = root / label
    assert trace.resolve().is_relative_to(root / "monitors")
    points = samples(trace)
    event = points[-1]
    why = reason(event)
    if not why:
        return False
    controller = root / audit.meta(label)
    status = None
    if why in ("memory_clock", "power_cap", "foreign_compute"):
        sidecar = json.loads(controller.read_text())
        assert sidecar["status"] < 0 and sidecar["monitor"] == label and sidecar["uuid"] == event["uuid"]
        status = sidecar["status"]
    else:
        assert len(points) == 1 and not controller.exists() and not any(p.exists() for p in job.paths)
    assert gpu == int(event["index"]) and trace.parent.name == event["uuid"]
    folder = root / "attempts/interrupted" / trace.name.split(".")[0]
    files, moves = [], []
    for path in job.paths:
        relative = path.relative_to(root)
        files.append(str(relative))
        mirror = root / "by-device" / event["uuid"] / relative
        if path.exists():
            assert audit.first(path)["board"]["monitor"] == label
            if mirror.exists():
                assert path.samefile(mirror)
                moves.append(mirror)
            moves.append(path)
        else:
            assert not mirror.exists()
    folder.mkdir(parents=True)
    shutil.copyfile(trace, folder / "trace.csv.gz")
    if why.startswith("power_cap") or why == "foreign_compute":
        shutil.copyfile(console, folder / "console.txt")
    if controller.exists():
        shutil.copyfile(controller, folder / "controller.json")
    for path in moves:
        target = folder / (str(path.relative_to(root)) + ".partial")
        target.parent.mkdir(exist_ok=True, parents=True)
        path.rename(target)
    event = dict(gpu=gpu, uuid=event["uuid"], panel=job.key, stage=job.stage, monitor=label,
                 reason=why, status=status, files=files, error=lines[-1])
    (folder / "incident.json").write_text(json.dumps(event, indent=2) + "\n")
    print("Guard interruption archived", why, gpu, job.key, job.stage, folder, flush=True)
    return True


def clock_events(path):
    """Find out-of-profile readings between the guard's periodic samples."""
    with gzip.open(path, "rt") as stream:
        for number, line in enumerate(stream, 1):
            event = json.loads(line)
            for field, reading in audit.readings(event):
                runtime.validate(reading)
                if reading["util"] >= 95 and reading["mem"] != runtime.MEM_MHZ:
                    yield dict(line=number, field=field, kind=event["kind"], seconds=event["s"], hw=reading)


def replay_orders(discarded, replacement):
    """Match workload and order fields of a completed job. Ignore all observed times."""
    fields = ("kind", "order", "params", "index", "run", "input_seed", "input_prefix",
              "phase", "length", "chunk", "hashes")
    orders = 0
    with gzip.open(discarded, "rt") as before, gzip.open(replacement, "rt") as after:
        for line, (left, right) in enumerate(zip(before, after, strict=True), 1):
            a, b = json.loads(left), json.loads(right)
            assert {k: a[k] for k in fields if k in a} == {k: b[k] for k in fields if k in b}, (line, replacement)
            orders += "order" in a
    return orders


def quarantine_clock(root, job, gpu, console):
    """A successful guard can miss a brief excursion sampled inside a process."""
    hits = [dict(path=str(p.relative_to(root)), **e) for p in job.paths for e in clock_events(p)]
    if not hits:
        return False
    from .archive import confirm
    tag = audit.first(job.output)["board"]["monitor"]
    info = json.loads((root / audit.meta(tag)).read_text())
    assert info["status"] == 0 and info["index"] == gpu and info["monitor"] == tag
    assert tag in console.read_text(errors="replace").splitlines()[0]
    assert all(not reason(v) for v in samples(root / tag))
    folder = root / "attempts/interrupted" / Path(tag).name.split(".")[0]
    moves, files = [], []
    for p in job.paths:
        confirm(p, root, gpu)
        assert audit.first(p)["board"]["monitor"] == tag
        path = p.relative_to(root)
        files.append(str(path))
        mirror = Path("by-device") / info["uuid"] / path
        moves.extend(((p, folder / path), (root / mirror, folder / mirror)))
    folder.mkdir(parents=True)
    for p, name in ((console, "console.txt"), (root / audit.meta(tag), "controller.json"), (root / tag, "trace.csv.gz")):
        shutil.copyfile(p, folder / name)
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    event = dict(gpu=gpu, uuid=info["uuid"], panel=job.key, stage=job.stage, monitor=tag, status=0,
                 reason="memory_clock_in_process", files=files, readings=hits)
    (folder / "incident.json").write_text(json.dumps(event, indent=2) + "\n")
    print("Guard interruption archived", event["reason"], gpu, job.key, job.stage, folder, flush=True)
    return True


def preserve(private, out):
    from .archive import sync
    for folder in sorted(private.glob("attempts/interrupted/*")):
        assert (folder / "incident.json").exists()
        for p in folder.rglob("*"):
            if p.is_file() and "by-device" not in p.relative_to(folder).parts:
                sync(p, out / "history/interrupted" / folder.name / p.relative_to(folder))


def replacement(root, path):
    prefix = "source/experiments/merge/"
    if path.startswith(prefix + "results/"):
        path = "merge/" + path.removeprefix(prefix + "results/")
    elif path.startswith(prefix):
        path = path.removeprefix(prefix)
    p = root / path
    assert p.resolve().is_relative_to(root)
    return p


def check_setup(folder, e, root):
    """Verify each setup failure and link the retained parameters to its replacement."""
    info = json.loads((folder / "controller.json").read_text())
    assert e["status"] == info["status"] == 1 and info["monitor"] == e["monitor"]
    assert e["error"] in (folder / "console.txt").read_text().splitlines()
    raw = folder / "initialization.jsonl.gz"
    if e["reason"] == "nms_model_dependency":
        assert (e["panel"], e["gpu"], e["stage"]) == ("nms_offset/lite", 1, "single")
        assert e["error"].startswith("FileNotFoundError:") and not raw.exists()
        assert e["error"].endswith("/nms_models/lite-0.jsonl.gz'")
        assert "tasks=list(plan(label,args.smoke))" in (folder / "console.txt").read_text()
        assert info["command"][3:] == ["experiments.merge.nms_offset", "--study", "lite"]
        assert not any(p["pids"] for p in samples(folder / "trace.csv.gz"))
        with gzip.open(replacement(root, e["files"][0]), "rt") as stream:
            env, cfg = (json.loads(next(stream)) for _ in range(2))
        assert env["seed"] == 698706 and cfg["study"] == cfg["model"] == "lite"
        assert not cfg["smoke"] and cfg["requests"] > 0
        return info["end"]
    if e["reason"] == "chain_shared_memory":
        assert (e["panel"], e["gpu"], e["stage"]) == ("chain/lm", 0, "0")
        assert info["command"][3:] == ["experiments.merge.chain", "--source", "lm", "--run", "0"]
        assert e["error"].startswith("triton.runtime.errors.OutOfResources:")
        assert "shared memory, Required: 131072, Hardware limit: 101376." in e["error"]
        with gzip.open(folder / "incomplete.jsonl.gz", "rt") as f:
            old, *partial = map(json.loads, f)
        assert old["board"]["monitor"] == e["monitor"]
        assert sum(t["kind"] == "time" for t in partial) == 9
        assert [partial[-1][k] for k in ("kind", "position", "pr", "index")] == ["case", 9, 3465, 8]
        with gzip.open(replacement(root, e["files"][0]), "rt") as f:
            new, *complete = map(json.loads, f)
        assert new["seed"] == old["seed"] and new["digest"].keys() == old["digest"].keys()
        assert old["digest"]["chain.py"] == sha256((BASE.parent / "chain.py").read_bytes()).hexdigest()
        assert {k for k, v in old["digest"].items() if v != new["digest"][k]} == {"chain.py"}
        assert complete[-1]["kind"] == "done" and complete[-2]["n"] == 136
        for a, b in zip(partial, complete[:len(partial)], strict=True):
            for key in ("kind", "pr", "index", "position", "q", "draw", "payload", "order"):
                assert a.get(key) == b.get(key), key
        blocked = complete[len(partial)]
        assert blocked["kind"] == "unavailable" and blocked["resource"] == "shared memory"
        assert blocked["required"] == 131072 and blocked["limit"] == 101376
        return info["end"]
    if e["reason"] == "git_utc_offset":
        assert (e["panel"], e["gpu"]) == ("review_fix/review", 2) and e["stage"] in ("0", "1", "2")
        assert "assert verified==read(ROWS)" in (folder / "console.txt").read_text()
        assert e["error"] == "AssertionError"
        with gzip.open(raw, "rt") as stream:
            original, = map(json.loads, stream)
        assert original["kind"] == "env" and original["board"]["monitor"] == e["monitor"]
        with gzip.open(replacement(root, e["files"][0]), "rt") as stream:
            env, config = [json.loads(next(stream)) for _ in range(2)]
        assert original["seed"] == env["seed"] and config["run"] == int(e["stage"])
        assert config["kind"] == "configuration" and config["sm"] == 142 and not config["smoke"]
        file = "review_fix_source.py"
        assert original["digest"][file] == sha256((BASE.parent / file).read_bytes()).hexdigest()
        assert original["digest"].keys() == env["digest"].keys()
        assert {k for k, v in original["digest"].items() if env["digest"][k] != v} == {file}
        ledger = read(BASE.parent / "review_fix_sources.csv")
        times = json.loads((folder / "utc.json").read_text())["times"]
        assert config["commits"] == ledger and set(times) == {r["name"] for r in ledger}
        assert {k for k, t in times.items() if t.endswith("Z")} == {"draft", "grid", "fixed"}
        assert all(datetime.fromisoformat(times[r["name"]]).isoformat() == r["time"] for r in ledger)
        return info["end"]
    if e["reason"] == "bias_local_dependency":
        from .bias import source
        model = e["panel"].removeprefix("bias_full/")
        assert (model, e["gpu"]) in (("g06p", 0), ("g09n", 0), ("swins", 2)) and e["stage"] == "0"
        assert e["error"].startswith("FileNotFoundError:") and not raw.exists()
        assert e["error"].endswith(f"bias_local/{model}-0.jsonl.gz'")
        assert info["command"][3:] == ["experiments.merge.bias_full", "--model", model, "--run", "0"]
        _, plan = source(replacement(root, e["files"][0]))
        assert plan["process_zero"] == sha256((root / f"merge/bias_local/{model}-0.jsonl.gz").read_bytes()).hexdigest()
        return info["end"]
    if e["reason"] == "suite_route_key":
        pr = int(e["panel"].removeprefix("suite/"))
        assert pr in (28713, 33137) and e["gpu"] == 1 and e["stage"] in ("0", "1", "2")
        assert e["error"] == "AssertionError" and not raw.exists()
        assert "assert p!=TOP or after==route(width,r)" in (folder / "console.txt").read_text()
        with gzip.open(replacement(root, e["files"][0]), "rt") as stream:
            env, plan = (json.loads(next(stream)) for _ in range(2))
        assert plan["kind"] == "plan" and plan["pr"] == pr and plan["run"] == int(e["stage"])
        assert not plan["smoke"] and env["seed"] == 961340 + 7 * pr + plan["run"]
        return info["end"]
    if e["reason"] == "warper_prefix_cache":
        model = e["panel"].removeprefix("warper/")
        assert (model, e["gpu"]) in (("tiny", 0), ("q25_3", 0)) and e["stage"] in ("0", "1", "2")
        assert e["error"].startswith("FileNotFoundError:") and e["error"].endswith(f"warper_tokens/{model}.json'")
        assert not raw.exists()
        current = replacement(root, e["files"][0])
        with gzip.open(current, "rt") as stream:
            env, cfg = (json.loads(next(stream)) for _ in range(2))
        assert cfg["kind"] == "model" and cfg["model"] == model and cfg["run"] == int(e["stage"])
        assert not cfg["smoke"] and env["seed"] == 6229835 + 1992921 * cfg["run"] + (4 * 2349073 if model == "q25_3" else 0)
        return info["end"]
    if e["reason"] == "paddle_block_selection":
        assert (e["panel"], e["gpu"]) == ("topk_switch/45312", 0) and e["stage"] in ("0", "1", "2")
        console = (folder / "console.txt").read_text()
        assert "valid_node(nodes[name],*SPECIAL[name])" in console and e["error"] == "AssertionError"
        with gzip.open(raw, "rt") as stream:
            env, cfg = map(json.loads, stream)
        assert env["kind"] == "env" and env["board"]["monitor"] == e["monitor"]
        assert cfg["kind"] == "panel" and cfg["pr"] == 45312 and cfg["run"] == int(e["stage"])
        with gzip.open(replacement(root, e["files"][0]), "rt") as stream:
            current, panel, donors = (json.loads(next(stream)) for _ in range(3))
        assert current["seed"] == env["seed"] and donors["sms"] == current["board"]["sms"] == 142
        assert {k: v for k, v in panel.items() if k != "s"} == {k: v for k, v in cfg.items() if k != "s"}
        changed = {"topk_switch.py", "topk_switch_design.py"}
        assert env["digest"].keys() == current["digest"].keys()
        assert {k for k, v in env["digest"].items() if v != current["digest"][k]} == changed
        for name in changed:
            assert env["digest"][name] == sha256((BASE.parent / name).read_bytes()).hexdigest()
        return info["end"]
    if e["reason"] == "native_library_path":
        assert (e["panel"], e["gpu"]) == ("topk/perf", 0) and e["stage"] in ("0", "1", "2")
        with gzip.open(raw, "rt") as stream:
            env, cfg, failed = map(json.loads, stream)
        assert env["kind"] == "env" and env["board"]["monitor"] == e["monitor"]
        assert cfg["kind"] == "change" and cfg["panel"] == "perf" and cfg["run"] == int(e["stage"])
        assert failed["kind"] == "project" and failed["returncode"] == 127 and not failed["stdout"]
        assert "error while loading shared libraries: libcudart.so.12" in failed["stderr"]
        with gzip.open(replacement(root, e["files"][0]), "rt") as stream:
            current, builds, first = (json.loads(next(stream)) for _ in range(3))
        assert current["seed"] == env["seed"] and current["digest"] == env["digest"]
        assert builds["builds"] == cfg["builds"] and first["kind"] == "project"
        assert all(failed[k] == first[k] for k in ("args", "mode", "side", "cap", "disable", "run"))
        assert first["returncode"] == 0 and "INSERT INTO test_backend_ops" in first["stdout"]
        return info["end"]
    if e["reason"] == "router_dependency":
        assert (e["panel"], e["gpu"], e["stage"]) == ("ci/ids", 2, "single")
        assert "FileNotFoundError" in e["error"] and "ci_router/router-0.jsonl.gz" in e["error"]
        with gzip.open(raw, "rt") as stream:
            env, cfg = map(json.loads, stream)
        assert env["kind"] == "env" and cfg["kind"] == "configuration"
        assert env["board"]["monitor"] == e["monitor"]
        current = audit.first(replacement(root, e["files"][0]))
        assert env["seed"] == current["seed"] == 9412 and env["digest"] == current["digest"]
        return info["end"]
    assert e["panel"] == "bnb_scope/1949-q3" and e["gpu"] == 0
    if e["stage"] == "0":
        assert e["reason"] == "nf4_input_setup" and "torch.Size([16])" in e["error"]
        with gzip.open(raw, "rt") as stream:
            env, cfg = map(json.loads, stream)
        assert env["kind"] == "env" and cfg["kind"] == "configuration"
        assert env["board"]["monitor"] == e["monitor"]
        old = (BASE.parent / "bnb_scope.py").read_bytes()
        assert env["digest"]["bnb_scope.py"] == sha256(old).hexdigest()
        current = audit.first(replacement(root, e["files"][0]))
        assert current["seed"] == env["seed"] and current["digest"]["bnb_scope.py"] != env["digest"]["bnb_scope.py"]
    else:
        assert e["reason"] == "requires_initial_setup" and e["stage"] in ("1", "2")
        assert e["error"].endswith("1949-q3-0.jsonl.gz") and not raw.exists()
    return info["end"]


def nf4(root, out):
    rows = []
    before = BASE / "bnb_scope"
    files = sorted((root / "merge/bnb_scope").glob("*.jsonl.gz"))
    assert len(files) == 18 and {p.name for p in files} == {p.name for p in before.glob("*.jsonl.gz")}
    for file in files:
        with gzip.open(file, "rt") as a, gzip.open(before / file.name, "rt") as b:
            env, cfg, packed = [json.loads(next(a)) for _ in range(3)]
            ref, original, initial = [json.loads(next(b)) for _ in range(3)]
        assert env["seed"] == ref["seed"]
        assert cfg["kind"] == original["kind"] == "configuration"
        assert not cfg["smoke"] and not original["smoke"]
        assert all(cfg[k] == original[k] for k in ("pr", "model", "run", "corpus", "archive", "prefill"))
        assert packed["kind"] == initial["kind"] == "packed" and packed["n"] == initial["n"]
        assert packed["equal"] and initial["equal"] and packed["synchronized"]
        assert packed["host_checked"] == 2 * packed["n"]
        assert sha256(struct.pack("<16f", *packed["nf4"])).hexdigest() == NF4
        rows.append(dict(file=file.name, gpu=env["board"]["index"], seed=env["seed"],
                         weights=packed["n"], codebooks=packed["host_checked"], nf4_fp32_le=NF4))
    write(out / "nf4_setup.csv", rows)


def verify(root, out):
    """Link every discarded job to a fresh, independent run on the same UUID."""
    from zipfile import ZipFile
    rows = []
    with ZipFile(root / "monitors.zip") as z:
        active = set(z.namelist())
        for folder in sorted(root.glob("history/interrupted/*")):
            e = json.loads((folder / "incident.json").read_text())
            tag = e["monitor"]
            assert tag not in active and folder.name == Path(tag).name.split(".")[0]
            if e["reason"] == "monitor_interrupted":
                points, stop = interrupted_monitor(folder, e)
            else:
                points = samples(folder / "trace.csv.gz")
            last = points[-1]
            assert all(not reason(r) for r in points[:-1])
            assert all(e["gpu"] == int(r["index"]) and e["uuid"] == r["uuid"] for r in points)
            end = int(last["ns"])
            if e["reason"] == "monitor_interrupted":
                end = stop
            elif e["reason"] == "memory_clock_in_process":
                # Both the completed, rejected raw log and the independent
                # trace are evidence. The latter did not see the excursion.
                assert not reason(last)
                info = json.loads((folder / "controller.json").read_text())
                assert info["status"] == e["status"] == 0 and info["monitor"] == tag
                assert info["index"] == e["gpu"] and info["uuid"] == e["uuid"]
                assert tag in (folder / "console.txt").read_text(errors="replace").splitlines()[0]
                hits = [dict(path=name, **reading)
                        for name in e["files"] for reading in clock_events(folder / name)]
                assert hits and hits == e["readings"]
                last = dict(last, **hits[0]["hw"])
                end = info["end"]
            elif e["reason"] in ("nf4_input_setup", "requires_initial_setup", "router_dependency", "bias_local_dependency",
                                  "git_utc_offset", "chain_shared_memory", "nms_model_dependency",
                                  "native_library_path", "paddle_block_selection", "warper_prefix_cache", "suite_route_key"):
                assert not reason(last)
                end = check_setup(folder, e, root)
            elif e["reason"] in ("memory_clock", "power_cap", "foreign_compute"):
                assert reason(last) == e["reason"]
                info = json.loads((folder / "controller.json").read_text())
                assert info["status"] == e["status"] < 0 and info["monitor"] == tag
                end = info["end"]
            else:
                assert e["reason"] == reason(last) and e["reason"] in ("busy_before_launch", "power_cap_before_launch")
                assert len(points) == 1 and not last["session"]
                assert e["status"] is None and not (folder / "controller.json").exists()
            if e["reason"].startswith("power_cap"):
                lines = (folder / "console.txt").read_text().splitlines()
                assert tag in lines[0] and lines[-1] == e["error"] and "'flags': 4" in lines[-1]
            if e["reason"] == "foreign_compute":
                lines = (folder / "console.txt").read_text().splitlines()
                assert tag in lines[0] and lines[-1] == e["error"] and int(last["other"]) > 0
            for file in e["files"]:
                target = replacement(root, file)
                fresh_env = audit.first(target)
                fresh = fresh_env["board"]
                assert fresh["uuid"] == e["uuid"] and fresh["monitor"] != tag
                replay = json.loads(z.read(audit.meta(fresh["monitor"])))
                assert replay["start"] > end
                if e["reason"] == "nms_model_dependency":
                    assert replay["command"] == json.loads((folder / "controller.json").read_text())["command"]
                    initial = audit.first(root / "merge/nms_models/lite-0.jsonl.gz")["board"]
                    assert end < json.loads(z.read(audit.meta(initial["monitor"])))["start"]
                orders = ""
                if e["reason"] == "memory_clock_in_process":
                    original = audit.first(folder / file)
                    assert original["board"]["monitor"] == tag and original["board"]["uuid"] == fresh["uuid"]
                    assert original["seed"] == fresh_env["seed"] and original["digest"] == fresh_env["digest"]
                    assert info["command"] == replay["command"]
                    orders = replay_orders(folder / file, target)
                rows.append(dict(gpu=e["gpu"], uuid=e["uuid"], reason=e["reason"], panel=e["panel"],
                                 stage=e["stage"], tag=tag, samples=len(points), sm=last["sm"],
                                 gr=last["gr"], mem=last["mem"], flags=last["flags"], temp=last["temp"],
                                 other=last["other"], exit_code=e["status"], file=str(target.relative_to(root)),
                                 replacement=fresh["monitor"], replayed_orders=orders))
    if rows:
        write(out / "interrupted.csv", rows)

