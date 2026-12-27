"""Separate host sync, per-thread work and problem size without counters."""
import argparse
import gc
import itertools
import math
import os
from pathlib import Path
import random

import torch
import tvm_ffi

from experiments.pilot.common import session, sync_time, telemetry, compare, load_py
from experiments.pilot.assets import digest, REV
from .build import HERE, CACHE, RESULTS, ENTRIES, entries, setup
from .cohort import load_case
from .control_build import ROOT, TAIL, VECTORS, load_one
from .fi_build import load, records
from .sites import opcheck

FILES = ("controls.py", "control_build.py", "CONTROLS.md", "fi_build.py", "dispatch.csv",
         "build.py", "locked.sh", "sites.py", "cohort.py", "ALIGNMENT.md")
OPS = ("routing", "routing0", "vector", "moe", "tail")


def fresh_events(run, jobs, phase, reset=None):
    """One call per interval, with queue priming and optional external reset."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in events:
        e.record()
    orders = []
    vals = {key: [] for key in jobs}
    for j in range(-3, 31):
        seq = run.order(jobs)
        if j >= 0:
            orders.append(seq)
        for key in seq:
            if reset is not None:
                reset(key)
            torch.cuda._sleep(1_000_000)
            run.scratch.fill_(j)
            events[0].record()
            _ = jobs[key]()
            events[1].record()
            events[1].synchronize()
            if j >= 0:
                vals[key].append(round(events[0].elapsed_time(events[1])*1e3, 6))
    run.write("time", phase=phase, prep="evict", order=orders, samples=vals, hw=telemetry())


def assess(run, jobs, phases=("repeat", "evict"), phase="graph", gold=None, checker=None):
    graphs = run.capture(jobs, phase)
    for fn, _ in graphs.values():
        fn()
    baseline = graphs["old"][1]
    for k, (_, out) in graphs.items():
        # Validate old against the separately captured A/A result too. The
        # upstream MoE checker explicitly rejects self-comparisons.
        reference = graphs["aa"][1] if k == "old" else baseline
        checks = opcheck(out, reference) if checker is None else checker(out, reference)
        if gold is not None:
            checks["reference"] = opcheck(out, gold)
        run.write("check", phase=phase, arm=k, **checks)
    for prep in run.order(phases):
        run.bench({k: v[0] for k, v in graphs.items()}, phase, prep=prep, blocks=31)


def routing(run, short):
    _, infra, funcs, _ = load_case(8)
    ctrl = {k: load_one(k) for k in ("probe", "release")}
    funcs.update({k: mod.optimized_impl for k, mod in ctrl.items()})
    predicate = {k: mod._get_module().sync_enabled() for k, mod in ctrl.items()}
    run.write("sync", predicate=predicate, env=os.environ.get("CUDA_LAUNCH_BLOCKING"))
    for i in run.order([0, 5] if short else range(len(infra.FULL_WORKLOADS))):
        case = infra.FULL_WORKLOADS[i]
        run.tags.update(index=i, name=case.name)
        x = infra.generate_inputs(case)
        jobs = {k: lambda f=fn: f(**x) for k, fn in funcs.items()}
        jobs["aa"] = jobs["old"]
        old = jobs["old"]()
        for k, fn in jobs.items():
            run.write("check", phase="direct", arm=k, **opcheck(fn(), old))
        fresh_events(run, jobs, "direct")
        assess(run, jobs)
        print("routing", i, predicate, flush=True)


def vector_inputs(short):
    if short:
        return [(4096, 1024, torch.float32, True, 0), (4096, 4096, torch.float16, True, 0)]
    widths = [128, 256, 512, 768, 1008, 1023, 1024, 1025, 1040, 1536, 2048,
              4080, 4095, 4096, 4097, 4112, 8192]
    cases = list(itertools.product([4096], widths, [torch.float32, torch.float16, torch.bfloat16],
                                   [True], [0]))
    cases += list(itertools.product([4096], [1024, 4096], [torch.float32, torch.float16],
                                    [False, True], [1]))
    cases += list(itertools.product([4096], [1024, 4096], [torch.float32, torch.float16],
                                    [False], [0]))
    cases += list(itertools.product([1, 32, 128, 512, 2048, 8192], [1024, 4096],
                                    [torch.float32, torch.float16], [True], [0]))
    return cases


def matched_output(fn, data, symmetric, offset):
    # Both buffers have the same displacement in *elements*. The common
    # vector store derives its prefix from the address of the input.
    mod = fn.__globals__["_module"]()
    out = torch.empty(data.numel()+offset, device=data.device, dtype=torch.int8)[offset:].view_as(data)
    scales = torch.empty((data.size(0), 1), device=data.device, dtype=torch.float32)
    azp = None if symmetric else torch.empty_like(scales, dtype=torch.int32)
    assert (data.data_ptr()//data.element_size() - out.data_ptr()) % 16 == 0
    mod.dynamic_scaled_int8_quant(out, data, scales, azp)
    return out, scales, azp


def vector(run, short):
    _, _, funcs, _ = load_case(116)
    for width in VECTORS:
        funcs[f"v{width}"] = load_one(f"v{width}").optimized_impl
    original = vector_inputs(short)
    extra = list(itertools.product([4096], [1024, 4096], [torch.float32, torch.float16],
                                   [False, True], [0, 1]))
    if short:
        extra = extra[:2]
    for i, (t, h, dt, sym, offset) in run.order(enumerate(original + extra)):
        if i < len(original) and offset:
            run.write("blocked", reason="int8_output_unaligned", index=i, t=t, h=h,
                      dtype=str(dt), symmetric=sym, offset=offset)
            continue
        key = 12343 + h*1000 + 10*t + run.tags["run"]
        torch.manual_seed(key)
        base = torch.rand((t, h), device="cuda", dtype=dt)*1000 - (0 if sym else 300)
        data = torch.empty(t*h+offset, device="cuda", dtype=dt)[offset:].view(t, h)
        data.copy_(base)
        run.tags.update(index=i, t=t, h=h, dtype=str(dt), symmetric=sym, offset=offset,
                        mod64=data.data_ptr()%64, seed_case=key)
        if i >= len(original):
            jobs = {k: lambda fn=fn: matched_output(fn, data, sym, offset) for k, fn in funcs.items()}
            phase = "matched_output"
        else:
            jobs = {k: lambda fn=fn: fn(input=data, symmetric=sym) for k, fn in funcs.items()}
            phase = "graph"
        jobs["aa"] = jobs["old"]
        assess(run, jobs, phase=phase)
        print("vector", i, t, h, dt, sym, offset, flush=True)


def moe(run, short):
    util, infra, funcs, _ = load_case(106)
    cases = [infra.FULL_WORKLOADS[0], infra.FULL_WORKLOADS[2]]
    if not short:
        for m, n, k in itertools.product((1, 8, 16), (128, 512, 1024), (128, 512, 1024)):
            if (m, n, k) == (1, 128, 128):
                continue
            cases.append(infra.Workload(f"sweep_{m}_{n}_{k}", m, n, k, 8, 2, False,
                                        128, True, torch.float16))
    for i, w in run.order(enumerate(cases)):
        torch.manual_seed(59971+i+run.tags["run"]*1000)
        x = infra.generate_inputs(w)
        assert w.m*w.topk <= 6*w.e
        run.tags.update(index=i, name=w.name, m=w.m, n=w.n, k=w.k, e=w.e, dtype=str(w.dtype),
                        topk=w.topk, g=w.group_size, block_n=x["block_size_n"],
                        block_m=x["block_size_m"], block_k=x["block_size_k"])
        run.write("dispatch", cuda_blocks_m=int(x["num_tokens_post_padded"].item())//x["block_size_m"],
                  k_splits=w.k//x["block_size_k"], n_chunks=math.ceil(w.n/x["block_size_n"]),
                  triton_config=[x[f"tri_block_size_{a}"] for a in ("m", "n", "k")])
        # Separate preallocated zero targets. Never alias the two old arms.
        calls = {"old": x, "new": x, "aa": dict(x, tri_output=torch.zeros_like(x["tri_output"]))}
        def fn(name):
            return funcs["new" if name == "new" else "old"](**calls[name])
        def reset(name):
            calls[name]["output" if name == "new" else "tri_output"].zero_()
        def together(name):
            reset(name)
            return fn(name)
        direct = {k: lambda k=k: fn(k) for k in calls}
        jobs = {k: lambda k=k: together(k) for k in calls}
        def compare_moe(actual, gold):
            from experiments.pilot.external import clean
            return dict(exact=torch.equal(actual, gold),
                        **clean(util.check_correctness(actual, gold, tolerance_from_reference_only=False)))
        # A/A and old are distinct buffers. Caller-supplied resets are outside
        # the events here, inside the graph in graph_with_clear.
        fresh_events(run, direct, "separate_reset", reset)
        assess(run, jobs, phase="graph_with_clear", checker=compare_moe)
        print("moe", w.name, flush=True)


def tail_inputs(short):
    if short:
        return [(256, 4096), (256, 4864)]
    dims = [2048, 2056, 2560, 3072, 4088, 4096, 4104, 4864,
            5632, 6144, 8184, 8192, 8200, 11008, 14336]
    return list(itertools.product((1, 16, 256, 4096), dims)) + [(16384, 8192)]


def tail(run, short):
    fns = dict(old=load(4733, "before"), new=load(4733, "after"))
    fns.update({k: load_one(k) for k in TAIL})
    fns["aa"] = fns["old"]
    for i, (t, w) in run.order(enumerate(tail_inputs(short))):
        run.tags.update(index=i, t=t, h=w, old_tail=w % (min(w//8, 1024)*8),
                        new_tail=w % (min(w//8, 256)*8), dtype="fp16")
        assert w % 8 == 0
        x = torch.randn(t, w*2, device="cuda", dtype=torch.float16)
        gold = (torch.nn.functional.silu(x[:, :w].float())*x[:, w:].float()).half()
        def call(f, buf):
            f(buf, x, False)
            return buf
        jobs = {k: lambda f=fn, y=torch.empty_like(gold): call(f, y) for k, fn in fns.items()}
        assess(run, jobs, checker=lambda v, b: dict(**compare(v, b, .01),
               passed=torch.allclose(v, b, rtol=.01, atol=.01)))
        for key, job in jobs.items():
            run.write("reference", arm=key, **compare(job(), gold, .01))
        print("tail", i, t, w, flush=True)


@torch.inference_mode()
def main(args):
    env = os.getenv("CUDA_LAUNCH_BLOCKING")
    if args.op in ("routing", "routing0"):
        assert env == ("0" if args.op == "routing0" else None)
    i = {"routing": 8, "routing0": 8, "vector": 116, "moe": 106}.get(args.op)
    if i is not None:
        setup(i)
    n = 0 if args.op == "routing0" else OPS.index(args.op)
    code = [str(HERE/f) for f in FILES]+["external.py"]
    with session(args.out/f"{args.op}-{args.run}.jsonl.gz", 90210+args.run+100*n, code) as run, \
            tvm_ffi.use_torch_stream():
        run.tags = dict(run=args.run, case=args.op)
        run.write("change", entry=entries()[i] if i else records()[4733], smoke=args.smoke,
                  upstream=REV if i else None, versions=tvm_ffi.__version__,
                  controls=digest(RESULTS/"control_builds.csv"), hw=telemetry())
        funcs = dict(routing=routing, routing0=routing, vector=vector, moe=moe, tail=tail)
        funcs[args.op](run, args.smoke)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--op", required=True, choices=OPS)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"controls")
    main(p.parse_args())
