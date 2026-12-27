"""Controlled and historical implementations on one fixed input per setting."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from math import prod
from pathlib import Path

import numpy as np
import torch

from experiments.pilot.common import session, sync_time, telemetry
from . import bags, bags_build, lanes, mapping_build, ort, ort_build, segments, segments_build
from .bags import guarded, sha
from .bags_source import digest
from .build import RESULTS
from .design import read
from .greedy_model import capture
from .mapping_design import (BLOCKS, PRS, PROCESSES, SCOPES, arms, config, design,
                             seed, timing_order, verify)
from .ort_design import tile

FILES = ("MAPPING.md", "mapping.py", "mapping_build.py", "mapping_design.py",
         "mapping_grid.csv", "mapping_pairs.csv", "mapping_plan_protocol.sha256",
         "bags_source.py", "bags.py", "segments.py", "lanes.py", "ort.py", "ort_design.py",
         "bags_build.py", "segments_build.py", "lanes_build.py", "ort_build.py",
         "aten_build.py", "driver_graph.py", "greedy_model.py", "locked.sh")


def library(pr, item):
    path = mapping_build.folder(pr, int(item["trace"])) / "operator.so"
    dll = ct.CDLL(str(path), mode=ct.RTLD_LOCAL)
    dll.map_configure.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]
    dll.map_configure.restype = ct.c_int
    if pr == 11053:
        dll.ort_setup.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ort.PARAMS)]
        dll.ort_setup.restype = ct.c_void_p
        dll.ort_launch.argtypes = [ct.c_void_p, ct.c_void_p]
        dll.ort_launch.restype = ct.c_int
        dll.ort_destroy.argtypes = [ct.c_void_p]
        dll.ort_destroy.restype = None
        return dll, dll
    torch.ops.load_library(path)
    return dll, getattr(torch.ops, item["symbol"]).run


def load(pr, run):
    controls = mapping_build.check(pr)
    diag = [library(pr, meta) for meta in controls]
    if pr == 43354:
        history, ops = lanes.load(pr)
    elif pr == 6835:
        history = [x for x in bags_build.check(installed=True)[0] if int(x["pr"]) == pr]
        ops = bags.link(pr)
    elif pr == 11053:
        history = [x for x in read(RESULTS / ort_build.MANIFEST) if int(x["pr"]) == pr]
        ops = {}
        for t in history:
            k = t["side"]
            assert digest(ort_build.library(pr, k).read_bytes()) == t["compiled"]
            ops[k] = ort.binary(pr, k)
    else:
        history = segments_build.check(installed=True)[0]
        ops = segments.ops()
    ops["aa"] = ops["old"]
    run.write("build", history=history, controls=controls, sm_count=torch.cuda.get_device_properties(0).multi_processor_count)
    return ops, diag


def bind_tile(stack, dll, inp, out, length):
    case = tile((1, inp.numel()), (length, 1))
    fields = ort.PARAMS()
    for i, seq in enumerate([(), case["shape"], case["out"], case["extra"][0]]):
        fields[i][0] = len(seq)
        for j, v in enumerate(seq):
            fields[i][j + 1] = v
    buffers = (ct.c_void_p * 2)(inp.data_ptr(), out.data_ptr())
    handle = dll.ort_setup(buffers, ct.byref(fields))
    if not handle:
        raise ValueError(case)
    stack.callback(dll.ort_destroy, handle)
    return partial(ort.launch, dll, handle, torch.cuda.current_stream().cuda_stream)


class Workload:
    def __init__(self, t, stack, r):
        self.t = t
        pr, m, length, w = (t[k] for k in ("pr", "m", "length", "work"))
        self.pr, self.index = pr, t["index"]
        self.raw, self.inputs, self.graphs = [], [], {}
        self.y = None
        self.stack = stack
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed(pr, r) + w)
        if pr == 43354:
            self.x = self.vector(torch.full((m,), length, device="cuda", dtype=torch.long))
            self.a = self.vector(torch.arange(1, m + 1, dtype=torch.long, device="cuda") * length)
            self.y = self.empty(w, torch.long)
            self.gold = torch.arange(w, device="cuda", dtype=torch.long) // length
        elif pr == 6835:
            self.x = self.vector(torch.randint(0, 100000, (w,), device="cuda", generator=gen, dtype=torch.long))
            self.a = self.vector(torch.arange(m + 1, dtype=torch.long, device="cuda") * length)
            self.rows = self.vector(torch.full((1,), 100000, dtype=torch.long, device="cuda"))
            self.y = self.empty(1, torch.long)
            self.gold = torch.zeros_like(self.y)
        elif pr == 11053:
            # Every equal-work comparison writes the very same byte stream.
            base = torch.randn(4096, device="cuda", generator=gen, dtype=torch.float)
            self.x = self.vector(base.repeat(m // 4))
            self.y = self.empty(w, torch.float)
            self.gold = base.repeat(w // 4096)
        else:
            self.common_sum = self.empty(m, torch.int32)
            self.x = self.vector(torch.randint(-7, 8, (w,), device="cuda", generator=gen, dtype=torch.int32))
            self.a = self.vector(torch.arange(m + 1, device="cuda", dtype=torch.int32) * (length * 256))
            self.gold = self.x.view(m, -1).sum(dim=1, dtype=torch.int64).int()
            assert length * 256 * 7 < 2**31

    def empty(self, count, dtype):
        buf, view = guarded(count, dtype)
        self.raw.append(buf)
        return view

    def vector(self, source):
        view = self.empty(source.numel(), source.dtype).copy_(source)
        self.inputs.append((view, source))
        return view

    def call(self, fn, controlled):
        if self.pr == 43354:
            return partial(fn, self.y, self.x, self.a, [])
        if self.pr == 6835:
            return partial(fn, self.rows, self.x, self.a, self.y, 1)
        if self.pr == 11053:
            return bind_tile(self.stack, fn, self.x, self.y, self.t["length"])
        extra = [self.common_sum] if controlled else []
        return partial(fn, 1, self.a, self.x, *extra)

    def intact(self):
        return (all(torch.equal(x, v) for x, v in self.inputs)
                and all(bool((b[:256] == -11111).all() and (b[-256:] == -11111).all()) for b in self.raw))

    def verify(self, arm, call, out):
        out.fill_(-111111113)
        call()
        assert torch.equal(out, self.gold) and self.intact(), (self.t, arm)

    def negative(self, arm, play):
        # Test the exercised WARNING operation, including controlled widths.
        indices = [0, self.x.numel() // 2, self.x.numel() - 1]
        original = self.x[indices].clone()
        self.x[indices] = 100019
        self.y.fill_(-21)
        play()
        count = int(self.y.item())
        repaired = bool((self.x[indices] == 0).all())
        self.x[indices] = original
        assert count == 3 and repaired and self.intact(), (arm, self.t, count)
        return count

    def prepare(self, run, ops, diag, smoke):
        nodes = {}
        probes = {}
        outputs = {}
        for a in run.order(arms(self.pr)):
            if a in ("old", "aa", "new"):
                fn = ops[a]
            else:
                cfg = config(self.t, a)
                dll, fn = diag[0]
                size = cfg["block"][0] if self.pr in (43354, 6835) else cfg["grid"][1]
                assert dll.map_configure(size, cfg["width"], None) == 0
            controlled = a not in ("old", "aa", "new")
            play, tensor, nodes[a] = capture(self.call(fn, controlled))
            out = tensor if self.pr == 6998 else self.y
            if self.pr == 6998 and controlled:
                assert out.data_ptr() == self.common_sum.data_ptr()
            assert out.shape == self.gold.shape and out.dtype == self.gold.dtype
            self.verify(a, play, out)
            if self.pr == 6835 and smoke:
                probes[a] = self.negative(a, play)
            outputs[a] = out.data_ptr()
            self.graphs[a] = (play, out)
        run.write("setup", case=self.t, nodes=nodes, inputs=[sha(x) for x, _ in self.inputs],
                  reference=sha(self.gold), output=outputs, probes=probes, valid=True)

    def trace(self, run, diag):
        dll, fn = diag[1]
        for a in arms(self.pr)[3:]:
            cfg = config(self.t, a)
            n = prod(cfg["grid"])
            size = cfg["block"][0] if self.pr in (43354, 6835) else cfg["grid"][1]
            # Each block writes its SM id and each thread its own item count.
            stat = torch.zeros((n, 257), dtype=torch.int32, device="cuda")
            stat[:, 0] = -1
            sync_time()
            assert dll.map_configure(size, cfg["width"], stat.data_ptr()) == 0
            call = self.call(fn, True)
            if self.y is not None:
                self.y.fill_(-111111113)
            value = call()
            output = value if self.pr == 6998 else self.y
            assert torch.equal(output, self.gold) and self.intact()
            obs = stat.cpu().numpy()
            ids, counts = obs[:, 0], obs[:, 1:]
            assert np.all(ids >= 0)
            want = np.zeros_like(counts)
            if self.pr in (43354, 6835):
                want[:, np.arange(256) % cfg["width"] < self.t["length"]] = cfg["loop"]
            else:
                want[:cfg["active"], :] = cfg["loop"]
            assert np.array_equal(want, counts), (a, self.t, cfg, np.unique(counts))
            active = counts.sum(1) > 0
            # Retain a compact, lossless reconstruction of the measured counters.
            patterns, inverse = np.unique(counts, axis=0, return_inverse=True)
            run.write("trace", index=self.index, arm=a, ids=ids.tolist(), patterns=patterns.tolist(),
                      pattern_id=inverse.ravel().tolist(), trace_sha=digest(obs.tobytes()),
                      participants=int(np.count_nonzero(counts)), elements=int(counts.sum()),
                      useful_blocks=int(active.sum()), useful_sms=len(set(ids[active])), valid=True)

    def confirm(self, run, phase):
        for a, (play, out) in self.graphs.items():
            self.verify(a, play, out)
        run.write("check", index=self.index, phase=phase, valid=True, count=len(self.graphs))


def timed(run, pr, r, items, scope):
    order = timing_order(pr, r, scope)
    calls = {f"{i}:{k}": row[0] for i, item in items.items() for k, row in item.graphs.items()}
    n = BLOCKS * len(calls)
    while len(run.events) < n:
        pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for e in pair:
            e.record()
        run.events.append(pair)
    for _ in range(3):
        for k in run.order(calls):
            calls[k]()
    start = sync_time()
    torch.cuda._sleep(10000000)
    cursor = 0
    for block in order:
        for k in block:
            a, b = run.events[cursor]
            cursor += 1
            play = calls[k]
            if scope == "evict":
                run.scratch.fill_(cursor % 251)
            else:
                play()
            a.record()
            play()
            b.record()
    wall = sync_time() - start
    samples = {k: [] for k in calls}
    for i, k in enumerate(k for block in order for k in block):
        a, b = run.events[i]
        samples[k].append(round(1000 * a.elapsed_time(b), 6))
    run.write("time", phase=scope, order=order, samples=samples, wall_s=wall, hw=telemetry())


def collect(pr, r, out):
    verify()
    dest = out / f"{pr}-{r}.jsonl.gz"
    with session(dest, seed(pr, r), ["../merge/" + x for x in FILES]) as run, ExitStack() as stack:
        ops, diag = load(pr, run)
        assert torch.cuda.get_device_capability() == (8, 0)
        items = {}
        for t in run.order(design(pr)):
            item = Workload(t, stack, r)
            items[item.index] = item
            item.prepare(run, ops, diag, r == 3)
        for scope in ([] if r == 3 else run.order(SCOPES)):
            timed(run, pr, r, items, scope)
            for item in items.values():
                item.confirm(run, scope)
        for item in items.values():
            item.trace(run, diag)
            item.confirm(run, "trace")
        run.write("finish", hw=telemetry(), count=len(items))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pr", type=int, choices=PRS, required=True)
    cli.add_argument("--run", type=int, choices=PROCESSES, required=True)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    collect(opt.pr, opt.run, opt.out)
