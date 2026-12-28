"""Stress four idle RTX 6000 Ada cards. Read only by default.

--expect GR MEM checks an existing clock configuration without changing it.
--lock GR MEM temporarily requests clocks with sudo, then resets to driver
defaults. Use only on reserved cards that have no pre-existing locks.
Run as an ordinary user with a CUDA-enabled PyTorch installation.
"""
import argparse
from contextlib import ExitStack
import os
import signal
import statistics
import subprocess
import sys
import time


def query(fields, kind="gpu"):
    output = subprocess.check_output(["nvidia-smi", "--query-" + kind + "=" + fields,
                                      "--format=csv,noheader,nounits"], text=True)
    return [line.split(", ") for line in output.splitlines()]


def load(seconds):
    import torch
    torch.manual_seed(27)
    a, b, c = [torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
               for _ in range(3)]
    for dtype in (torch.float16, torch.bfloat16):
        a, b, c = (x.to(dtype) for x in (a, b, c))
        torch.mm(a, b, out=c)
        torch.cuda.synchronize()
        print(dtype, time.time(), flush=True)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for _ in range(32):
                torch.mm(a, b, out=c)
            torch.cuda.synchronize()
        print("end", time.time(), flush=True)


def stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait()


def reset_clock(uuid, flag):
    # Allow reauthentication if sudo's credential cache expired during the run.
    subprocess.run(["sudo", "nvidia-smi", "-i", uuid, flag], check=True)


def check(seconds, lock, expect=None):
    target = lock or expect
    devices = query("index,uuid,name")
    if len(devices) != 4 or any(name != "NVIDIA RTX 6000 Ada Generation"
                                for _, _, name in devices):
        sys.exit("Expected four RTX 6000 Ada cards")
    if query("pid", "compute-apps"):
        sys.exit("GPU compute process detected")
    with ExitStack() as stack:
        if lock:
            subprocess.run(["sudo", "-v"], check=True)
            if query("pid", "compute-apps"):
                sys.exit("GPU became busy during sudo authentication")
            for i, uuid, _ in devices:
                cmd = ["sudo", "-n", "nvidia-smi", "-i", uuid]
                for flag, reset, mhz in zip(("-lgc", "-lmc"), ("-rgc", "-rmc"), lock):
                    subprocess.run([*cmd, flag, f"{mhz},{mhz}"], check=True)
                    stack.callback(reset_clock, uuid, reset)
        workers = {}
        samples = {i: [] for i, _, _ in devices}
        for i, uuid, _ in devices:
            proc = subprocess.Popen([sys.executable, __file__, "--worker", str(seconds)],
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
                                    stdout=subprocess.PIPE, text=True)
            stack.callback(stop, proc)
            workers[i] = proc
        started = time.monotonic()
        report_at = started + 15
        while any(p.poll() is None for p in workers.values()):
            now = time.monotonic()
            if now - started > 2 * seconds + 60:
                sys.exit("Worker timeout")
            if any(p.poll() not in (None, 0) for p in workers.values()):
                sys.exit("GPU worker failed")
            for i, sm, gr, mem, util, temp, flags in query(
                    "index,clocks.sm,clocks.gr,clocks.mem,utilization.gpu,"
                    "temperature.gpu,clocks_event_reasons.active"):
                samples[i].append((time.time(), int(sm), int(gr), int(mem),
                                   int(util), int(temp), int(flags, 16)))
                if int(temp) >= 90:
                    sys.exit(f"GPU {i} reached {temp} C, stopping the test")
            if now >= report_at:
                print(f"{now-started:.0f}s SM MHz by GPU",
                      {i: rows[-1][1] for i, rows in samples.items()}, flush=True)
                report_at += 30
            time.sleep(.2)
        valid = True
        for i, proc in workers.items():
            lines = proc.stdout.read().splitlines()
            if proc.returncode or len(lines) != 4:
                sys.exit(f"GPU {i} load failed")
            for start, end in zip(lines[::2], lines[1::2]):
                name, a = start.split()
                b = float(end.split()[1])
                rows = [r for r in samples[i] if float(a)+2 < r[0] < b-.2]
                if len(rows) < seconds:
                    sys.exit(f"GPU {i} insufficient samples")
                _, sm, gr, mem, util, temp, flags = zip(*rows)
                print(f"GPU {i} {name} n={len(rows)} SM min/median/max "
                      f"{min(sm)}/{statistics.median(sm)}/{max(sm)} MHz "
                      f"memory {sorted(set(mem))} MHz peak {max(temp)} C "
                      f"min util {min(util)}% flags {sorted(set(flags))}")
                failures = [r for r in rows if r[4] < 95 or
                            (target and r[1:4] != (target[0], target[0], target[1]))]
                if failures:
                    valid = False
                    at, s, g, m, u, t, mask = failures[0]
                    print(f"  {len(failures)} failed samples, first at {at-float(a):.2f}s "
                          f"SM={s} graphics={g} memory={m} utilization={u}% "
                          f"temperature={t} C events={mask:#x}")
        if not valid:
            sys.exit("Clock or load check failed")
        if lock:
            print("All sampled clocks matched under load. Resetting clocks.")
        elif expect:
            print("All sampled clocks matched under load. Settings unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=120, help="per dtype")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expect", type=int, nargs=2, metavar=("GR", "MEM"))
    mode.add_argument("--lock", type=int, nargs=2, metavar=("GR", "MEM"))
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        load(args.worker)
    else:
        if args.seconds < 6:
            parser.error("Use at least six seconds per dtype")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        check(args.seconds, args.lock, args.expect)
