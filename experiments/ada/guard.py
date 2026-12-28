"""Reserve one physical board for a process tree and sample it without changing clocks."""
import argparse
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import runtime


def foreign(pids, session):
    others = []
    for pid in pids:
        try:
            if not session or os.getsid(pid) != session:
                others.append(pid)
        except ProcessLookupError:
            pass
    return others


def run(index, command):
    import pynvml as nv
    if not __debug__ or not command:
        raise ValueError("Require Python assertions and a command")
    root = Path(os.environ["ADA_ROOT"]).resolve()
    nv.nvmlInit()
    d = nv.nvmlDeviceGetHandleByIndex(index)
    uuid = nv.nvmlDeviceGetUUID(d)
    if nv.nvmlDeviceGetName(d) != runtime.NAME:
        raise RuntimeError(f"Unexpected GPU at {index}")
    dest = root / "monitors" / uuid
    dest.mkdir(parents=True, exist_ok=True)
    name = dest / f"{time.time_ns()}-{os.getpid()}.csv.gz"
    tag = str(name.relative_to(root))
    lock = dest / "device.lock"
    cache = root / "runtime" / uuid
    env = dict(os.environ, ADA_UUID=uuid, ADA_MONITOR=tag, CUDA_VISIBLE_DEVICES=uuid,
               SM_MHZ=str(runtime.SM_MHZ), MEM_MHZ=str(runtime.MEM_MHZ),
               TRITON_CACHE_DIR=str(cache / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
               CUDA_CACHE_PATH=str(cache / "driver"))
    print(f"GPU {index} {uuid} monitor={tag}", flush=True)
    with lock.open("a") as mutex, gzip.open(name, "xt", compresslevel=3) as log:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        writer = None

        def sample(session):
            nonlocal writer
            pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(d)]
            snap = runtime.snapshot(d, len(foreign(pids, session)))
            row = dict(ns=time.time_ns(), index=index, uuid=uuid, session=session,
                       pids=" ".join(map(str, pids)), **snap)
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            runtime.validate(snap, active=snap["util"] >= 95 and bool(pids))

        sample(None)
        started = time.time_ns()
        job = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            while job.poll() is None:
                sample(job.pid)
                try:
                    job.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
            sample(job.pid)
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
                try:
                    job.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                    job.wait()
            name.with_suffix(".json").write_text(json.dumps(dict(
                uuid=uuid, index=index, start=started, end=time.time_ns(),
                command=command, status=job.returncode, monitor=tag), indent=2) + "\n")
        return job.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    opt = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(run(opt.gpu, opt.command))


if __name__ == "__main__":
    main()
