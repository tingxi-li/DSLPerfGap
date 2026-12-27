"""Compare two benchmark schedules that differ only in input binding."""
import argparse
import gc
from pathlib import Path
import statistics as st

from experiments.pilot.assets import digest, REV, ENTRIES
from .binding_build import SG, FI, WORK
from .binding_trace import N, D, callbacks
from .build import RESULTS, HERE, entries, setup
from .cohort import load_case
from .design import read
from .stats import data, pair, write_csv

ARMS = ("fi", "new", "torch", "old")
FILES = ("binding.py", "binding_build.py", "binding_trace.py", "BINDING.md", "binding_callbacks.csv",
         "binding_ranges.csv", "fi_build.py", "cohort.py", "build.py", "locked.sh")


def validate(x, weight, y):
    """Chunk only the calculation of the reference to limit temporary memory."""
    import torch
    assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
    flag = torch.ones((), device=x.device, dtype=torch.bool)
    high = torch.zeros((), device=x.device)
    width = x.size(-1)
    for a, b in zip(x.view(-1, width).split(131072), y.view(-1, width).split(131072), strict=True):
        z = a.float()
        ref = (z*torch.rsqrt(z.square().mean(-1, keepdim=True)+1e-6)*weight.float()).bfloat16().float()
        diff = (b.float()-ref).abs()
        high = torch.maximum(high, diff.max())
        flag &= (diff <= .02*(1+ref.abs())).all()
    finite = bool(torch.isfinite(high))
    return dict(finite=finite, exact=bool(high == 0), valid=bool(flag) and finite,
                max_abs=float(high) if finite else None)


def operations():
    import torch
    import tvm_ffi
    from experiments.pilot.common import load_py
    task = ENTRIES/entries()[82]
    setup(82)
    _, _, jobs, _ = load_case(82)
    target = load_py("sg_binding_17305", task/"target.py")
    info, = read(RESULTS/"binding_build.csv")
    binary = Path((WORK/"so.txt").read_text().strip())
    assert info["flashinfer"] == FI and info["sglang"] == SG
    assert digest(task/"target.py") == info["target"] and digest(binary) == info["binary"]
    fi = tvm_ffi.load_module(str(binary))

    def reference(x, weight):
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps=1e-6)

    def flash(x, weight):
        out = torch.empty_like(x)
        fi.rmsnorm(out, x, weight, 1e-6, False)
        return out

    def old(x, weight):
        return jobs["old"](x=x, weight=weight, eps=1e-6)

    return dict(fi=flash, new=target.triton_one_pass_rms_norm, torch=reference, old=old), info


def collect(run, funcs, width, smoke):
    import torch
    import triton.testing
    from experiments.pilot.common import sync_time, telemetry
    lengths = (N[0], N[4], N[-1]) if smoke else N
    arrays = [torch.randn((n, 40, width), dtype=torch.bfloat16, device="cuda") for n in lengths]
    weights = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    selected = {}
    seen = {}

    def tracked(f, name):
        def apply(x):
            seen[name] = tuple(x.shape)
            return f(x, weights)
        return apply

    for bind in (0, 1):
        for name, f in funcs.items():
            selected[bind, name] = callbacks(arrays, tracked(f, name), bind)
    for x in arrays:
        for name in run.order(funcs):
            f = selected[1, name][tuple(x.shape)]
            for _ in range(3):
                f()
            run.write("check", label=x.shape[0], arm=name, **validate(x, weights, f()))
        torch.cuda.empty_cache()
    for x in run.order(arrays):
        label = x.shape[0]
        for bind in run.order((0, 1)):
            for name in run.order(ARMS):
                f = selected[bind, name][tuple(x.shape)]
                seen.clear()
                start = sync_time()
                timing = triton.testing.do_bench_cudagraph(f, quantiles=[.5, .2, .8])
                duration = sync_time()-start
                assert seen[name] == (label if bind else lengths[-1], 40, width)
                run.write("timer", label=label, bind=bind, actual=seen[name][0], arm=name,
                          us=[float(x)*1000 for x in timing], duration=duration, hw=telemetry())
        gc.collect()
        torch.cuda.empty_cache()
        graph = run.capture({k: selected[1, k][tuple(x.shape)] for k in ("old", "new", "fi")}
                            | {"aa": selected[1, "old"][tuple(x.shape)]}, "bound")
        for k, (play, y) in graph.items():
            play()
            run.write("captured", label=label, arm=k, **validate(x, weights, y))
        for prep in run.order(("evict", "repeat")):
            run.bench({k: f for k, (f, _) in graph.items()}, "bound", prep=prep, blocks=31, label=label)
        del graph, play, y
        torch.cuda.empty_cache()
        print(width, label, flush=True)


def measure(args):
    import torch
    from experiments.pilot.common import session, telemetry
    path = args.out/f"sweep-{args.run}.jsonl.gz"
    with torch.inference_mode(), session(path, 720993+args.run, [str(HERE/k) for k in FILES]) as run:
        funcs, info = operations()
        run.tags = dict(pr=17305, run=args.run)
        run.write("config", smoke=args.smoke, compilation=info, revision=REV)
        for d in run.order((128,) if args.smoke else D):
            run.tags.update(width=d)
            collect(run, funcs, d, args.smoke)
            run.write("complete", hw=telemetry())
            torch.cuda.empty_cache()


def analyze(raw):
    times = {(r["width"], r["label"], r["arm"], r["bind"]): r
             for r in raw if r["kind"] == "timer"}
    checks = {(r["width"], r["label"], r["arm"], r["kind"]): r
              for r in raw if r["kind"] in ("check", "captured")}
    assert (len(times), len(checks)) == (216, 216)
    for (d, n, arm, b), t in times.items():
        assert t["actual"] == (n if b else N[-1]) and min(t["us"]) > 0
    for d in D:
        for n in N:
            for arm in ARMS:
                valid = all(checks[d, (n if b else N[-1]), arm, "check"]["valid"] for b in (0, 1))
                t0, t1 = (times[d, n, arm, b]["us"][0] for b in (0, 1))
                yield dict(run=raw[1]["run"], width=d, label=n, arm=arm, valid=int(valid),
                           late_us=t0, bound_us=t1, inflation=t0/t1,
                           exact=checks[d, n, arm, "check"]["exact"])


def paired(raw):
    checks = {(x["width"], x["label"], x["arm"]): x for x in raw if x["kind"] == "captured"}
    for x in raw:
        if x["kind"] != "time":
            continue
        d, n = x["width"], x["label"]
        a = x["samples"]
        assert all(sorted(s) == sorted(a) for s in x["order"]) and len(x["order"]) == 31
        for name, anchor in (("new", "old"), ("new", "fi"), ("aa", "old")):
            valid = int(all(checks[d, n, k]["valid"] for k in (name, anchor)))
            yield dict(run=x["run"], width=d, label=n, arm=name, base=anchor,
                       prep=x["prep"], valid=valid, **pair(a[anchor], a[name]))


def report(root=RESULTS, dest=RESULTS/"tables"):
    timed, effects, summary = [], [], []
    for r in range(3):
        rows = data(root/"binding"/f"sweep-{r}.jsonl.gz")
        assert rows[1]["run"] == r and not rows[1]["smoke"]
        timed.extend(analyze(rows))
        effects.extend(paired(rows))
    assert len(timed) == 324 and len(effects) == 486
    for d in D:
        for arm in ARMS:
            tests = [t for t in timed if t["width"] == d and t["arm"] == arm]
            assert len(tests) == 27
            def series(k):
                return [st.median(t[k] for t in tests if t["label"] == n) for n in N]
            late, bound = series("late_us"), series("bound_us")
            summary.append(dict(width=d, arm=arm, valid=int(all(t["valid"] for t in tests)),
                                late_span=max(late)/min(late), bound_span=max(bound)/min(bound),
                                smallest_late_us=late[0], smallest_bound_us=bound[0],
                                inflation=st.median(t["inflation"] for t in tests if t["label"] == N[0])))
    from .graph_report import by
    cells = []
    keys = ("width", "label", "arm", "base", "prep")
    for case, group in by(effects, keys).items():
        confirm = [t for t in group if t["run"]]
        assert set(t["run"] for t in confirm) == {1, 2} and len(confirm) == 2
        valid = all(x["valid"] for x in group)
        cells.append(dict(zip(keys, case)) | dict(valid=int(valid),
                           ratio=st.mean(x["ratio"] for x in confirm),
                           lower=min(x["lo"] for x in confirm), upper=max(x["hi"] for x in confirm),
                           gain=int(valid and max(x["hi"] for x in confirm) <= 1/1.1),
                           loss=int(valid and min(x["lo"] for x in confirm) > 1.2)))
    for key, records in (("timer", timed), ("paired", effects), ("summary", summary), ("cells", cells)):
        write_csv(dest/f"binding_{key}.csv", records)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", action="store_true")
    p.add_argument("--run", type=int, choices=(0, 1, 2))
    p.add_argument("--out", type=Path, default=RESULTS/"binding")
    p.add_argument("--smoke", action="store_true")
    opts = p.parse_args()
    if opts.report:
        print(*report(), sep="\n")
    else:
        assert opts.run is not None
        measure(opts)
