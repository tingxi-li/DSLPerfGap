"""Synchronized wall timing and untimed NMS audit hooks, also used on detector inputs."""
from functools import partial
import gc
import time

import numpy as np
import torch
import torchvision

from experiments.pilot.common import telemetry
from .nms_build import functions
from .nms_design import ARMS, implementation, counts, occupancy
from .nms_source import digest


def table(tables, names):
    ns = {}
    result = {}
    for label in names:
        tag = implementation(label)
        arm = ARMS[tag]
        key = (arm.wrapper, arm.native)
        if key not in ns:
            ns[key] = functions(*key, tables)
        result[label] = getattr(ns[key], arm.entry)
    return result


def fingerprint(x):
    x = np.ascontiguousarray(x)
    assert x.dtype != object
    return digest(x.tobytes())


def input_record(args, expected):
    boxes, scores, *tail = args
    x, s = boxes.cpu().numpy(), scores.cpu().numpy()
    labels = tail[0].cpu().numpy() if len(tail)>1 else np.zeros(len(s), dtype=np.int64)
    assert x.shape == (len(s), 4) and s.shape == labels.shape == (len(s),)
    assert x.dtype == s.dtype == np.float32 and labels.dtype == np.int64
    assert np.isfinite(x).all() and np.isfinite(s).all()
    assert (x >= 0).all() and (labels >= 0).all()
    hist = counts(labels)
    keep = s[expected]
    return dict(n=len(s), kept=len(expected), nclasses=len(hist), sizes=hist,
                occupancy=occupancy(hist), threshold=float(tail[-1]),
                ties=len(s)-len(np.unique(s)), kept_ties=len(keep)-len(np.unique(keep)),
                boxes=fingerprint(x), scores=fingerprint(s), labels=fingerprint(labels),
                oracle=fingerprint(expected), dtype=str(x.dtype),
                invalid_area=int((x[:, 2:] <= x[:, :2]).any(axis=1).sum()))


def index_result(y, expected):
    assert y.ndim == 1 and y.dtype == torch.int64 and y.is_cuda
    obs = y.cpu().numpy()
    return dict(exact=np.array_equal(obs, expected), kept=len(obs), indices=fingerprint(obs),
                same_set=np.array_equal(np.sort(obs), np.sort(expected)))


def trace(name, args, tables, expected):
    log = []
    unit = ARMS[implementation(name)]
    methods = functions(unit.wrapper, unit.native, tables, log)
    output = getattr(methods, unit.entry)(*args)
    check = index_result(output, expected)
    sizes = [v for k, v in log if k == "one"]
    path = [k for k, v in log if k in ("loop","offset")]
    if not path:
        if unit.entry == "one":
            path = ["one"]
        else:
            assert unit.wrapper in ("initial", "legacy")
            path = ["offset"]
    assert path == [unit.path(len(args[0]))]
    assert sum(sizes) == len(args[0])
    return dict(**check, path=path[0], calls=len(sizes), native=unit.native,
                sizes=sizes, bytes=sum(v*((v+63)//64)*8 for v in sizes),
                max_bytes=max((v*((v+63)//64)*8 for v in sizes), default=0))


def peak(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    high = torch.cuda.max_memory_allocated()
    del out
    return high-baseline, high


def wall(run, funcs, phase, blocks, warm, prepare=None):
    """One call per sample, no queued work from the previous arm or setup callback."""
    order = [run.order(funcs) for _ in range(blocks)]
    times = {k: [] for k in funcs}
    for _ in range(warm):
        for key in run.order(funcs):
            if prepare:
                prepare(key)
            funcs[key]()
    torch.cuda.synchronize()
    sync = torch.cuda.synchronize
    clock = time.perf_counter_ns
    disable_gc = gc.isenabled()
    if disable_gc:
        gc.disable()
    try:
        start = clock()
        for perm in order:
            for key in perm:
                if prepare:
                    prepare(key)
                call = funcs[key]
                sync()
                t = clock()
                out = call()
                sync()
                elapsed = clock()-t
                del out
                times[key].append(elapsed/1e3)
        elapsed = (clock()-start)/1e9
    finally:
        if disable_gc:
            gc.enable()
    run.write("time", phase=phase, inner=1, warm=warm, order=order, samples=times,
              wall_s=elapsed, hw=telemetry())
    return times


def history(run, funcs, pair, smoke):
    """Original loop convention. Keep its lower-of-two median and sample std in the analysis."""
    for key in run.order(pair):
        call = funcs[key]
        torch.cuda.synchronize()
        call()
        times = []
        for _ in range(1 if smoke else 30):
            t = time.perf_counter_ns()
            call()
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns()-t)/1e3)
        run.write("history", arm=key, samples=times, hw=telemetry())


def bind(flat, args):
    return {key: partial(fn, *args) for key, fn in flat.items()}


def stock(args):
    fn = torchvision.ops.nms if len(args) == 3 else torchvision.ops.batched_nms
    return fn(*args)
