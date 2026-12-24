"""On-device, paired timing, numeric checks and append-only measurement records."""
import contextlib
import gzip
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import pynvml as nv
import torch

from .assets import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"


def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def suite(op, backend, cfg=None):
    # Freeze the entire config at import (several kernels bind default
    # arguments at definition time). Do not modify the shared tuning cache.
    from unittest.mock import patch
    sys.path.insert(0, str(ROOT / "ViperBench"))
    with patch("tuning.cache.get_best_config", return_value=dict(cfg or {})):
        mod = load_py(f"fixed_{op}_{backend}", ROOT / "ViperBench" / op / f"{backend}_impl.py")
    assert getattr(mod, "_TUNED", {}) == (cfg or {})
    return mod


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def telemetry():
    device = nv.nvmlDeviceGetHandleByIndex(0)
    return dict(sm=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                mem=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM),
                watts=round(nv.nvmlDeviceGetPowerUsage(device)/1000, 1),
                temp=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                other=len([p for p in nv.nvmlDeviceGetComputeRunningProcesses(device)
                           if p.pid != os.getpid()]))


class Run:
    def __init__(self, file, seed):
        self.file = file
        self.rng = random.Random(seed)
        self.t0 = time.perf_counter()
        self.tags = {}
        self.scratch = torch.empty(256 * 1024**2, device="cuda", dtype=torch.uint8)
        self.scratch.zero_()
        self.events = []

    def write(self, kind, **kwargs):
        data = {"kind": kind, "s": round(time.perf_counter()-self.t0, 5),
                **self.tags, **kwargs}
        self.file.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        self.file.flush()

    def order(self, names):
        names = list(names)
        self.rng.shuffle(names)
        return names

    def capture(self, funcs, phase, warm=3):
        graphs = {}
        for name in self.order(funcs):
            fn = funcs[name]
            start = sync_time()
            for _ in range(warm):
                fn()
            compiled = sync_time()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = fn()
            graph.replay()
            end = sync_time()
            # Keep graph instance alive with its bound replay method.
            graphs[name] = (graph.replay, out)
            self.write("setup", phase=phase, arm=name, warm_s=compiled-start, capture_s=end-compiled)
        return graphs

    def bench(self, funcs, phase, blocks=15, inner=1, prep=None, warm=3, **tags):
        """Times are microseconds per invocation. samples[arm][i] share block i.

        The optional warm touch or eviction precedes *each* start event. Enqueue
        work before short event sequences so the host can submit ahead. Events
        include any GPU idle gaps between their timestamps.
        """
        assert prep in (None, "repeat", "evict")
        names = tuple(funcs)
        schedule = [self.order(names) for _ in range(blocks)]
        count = len(names) * blocks
        while len(self.events) < count:
            pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for event in pair:
                event.record()
            self.events.append(pair)
        for _ in range(warm):
            for name in self.order(names):
                funcs[name]()
        t0 = sync_time()
        # Prime the GPU queue for event pairs, outside all intervals.
        torch.cuda._sleep(10000000 if prep else 600000)
        i = 0
        for row in schedule:
            for name in row:
                fn = funcs[name]
                a, b = self.events[i]
                i += 1
                if prep == "repeat":
                    fn()
                elif prep == "evict":
                    self.scratch.fill_(i % 251)
                a.record()
                for _ in range(inner):
                    fn()
                b.record()
        t1 = sync_time()
        values = {name: [] for name in names}
        for i, name in enumerate(name for row in schedule for name in row):
            a, b = self.events[i]
            values[name].append(round(a.elapsed_time(b) * 1000 / inner, 6))
        self.write("time", phase=phase, inner=inner, prep=prep, samples=values,
                   order=schedule, wall_s=t1-t0, hw=telemetry(), **tags)
        return values


@contextlib.contextmanager
def session(filename, seed, code=()):
    nv.nvmlInit()
    if telemetry()["other"]:
        raise RuntimeError("Another compute process is using GPU 0")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    filename.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(filename, "xt", compresslevel=5) as file, torch.cuda.stream(torch.cuda.Stream()):
        run = Run(file, seed)
        paths = [HERE / name for name in ("PROTOCOL.md", "assets.py", "common.py", *code)]
        versions = {k: importlib.metadata.version(k) for k in
                    ("torch", "triton", "tilelang", "numpy", "transformers", "nvidia-ml-py")}
        run.write("env", seed=seed, python=sys.version.split()[0], packages=versions,
                  gpu=torch.cuda.get_device_name(), driver=nv.nvmlSystemGetDriverVersion(),
                  cuda=torch.version.cuda, nvcc=subprocess.check_output(
                      ["nvcc", "--version"], text=True).splitlines()[-1],
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  digest={p.name: digest(p) for p in paths}, hw=telemetry())
        yield run
        torch.cuda.synchronize()
        run.write("done", allocated=torch.cuda.max_memory_allocated(), hw=telemetry())


def compare(y, ref, tol=1e-3):
    """Report strict allclose, relative L2, finiteness and exactness separately."""
    assert y.shape == ref.shape and y.dtype == ref.dtype, (y.shape, ref.shape, y.dtype, ref.dtype)
    a, b = y.float(), ref.float()
    err = (a-b).abs()
    maximum = err.max().item()
    if not maximum < float("inf"):
        return dict(max_abs=None, rel_l2=None, strict=False, exact=False, finite=False)
    rel = (torch.linalg.vector_norm(err) / torch.linalg.vector_norm(b).clamp_min(1e-30)).item()
    return dict(max_abs=maximum, rel_l2=rel, strict=bool((err <= tol + tol*b.abs()).all()),
                exact=maximum == 0, finite=True)
