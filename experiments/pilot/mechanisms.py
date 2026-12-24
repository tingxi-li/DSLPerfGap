"""Calculate specific within-block contrasts, JIT checks and release diagnostics."""
import argparse
import csv
from pathlib import Path
from statistics import median

from .report import RESULTS, read, save, ratio


def contrast(r, a, b):
    x = r["samples"]
    med, lo, hi = ratio(x[a], x[b])
    return dict(new=a, base=b, new_us=median(x[a]), base_us=median(x[b]), ratio=med, lo=lo, hi=hi)


def pairs(folder):
    plans = {
        "reductions": [("after", "before"), ("after128", "after"), ("reread", "after"),
                       ("stream", "after"), ("frag2048", "suite")],
        "stores": [("pinned", "lanes1"), ("lanes32", "lanes1"), ("lanes256", "lanes1"),
                   ("lanes256", "library")],
        "ln": [("naive32", "naive128"), ("naive1", "naive32"), ("optimized", "naive128"),
               ("optimized", "naive32"), ("centered32", "optimized"), ("centered32", "library")],
        "legacy": [("auto", "torch"), ("fixed", "torch"), ("auto", "fixed"), ("auto", "silu"),
                   ("triton", "torch"), ("triton", "native"), ("tile", "torch"), ("tile", "native")],
        "linear": [("paper_tr", "paper_ref"), ("paper_tile", "paper_ref"), ("prepaid_tile", "paper_tile"),
                   ("eager32", "paper_ref"), ("eager16", "eager32"), ("compile32", "eager32"),
                   ("paper_tile", "eager16"), ("prepaid_tile", "eager16"),
                   ("tile32", "eager32"), ("tile32", "paper_tile"), ("prepaid32", "tile32"),
                   ("prepaid32", "eager32"), ("prepaid32", "compile32"), ("compile16", "eager16"),
                   ("fused32", "split32"), ("fused32", "eager32"), ("fused32", "compile32")],
        "versions": [("new_before", "old_before"), ("new_after", "old_after"),
                     ("old_after", "old_before"), ("new_after", "new_before"),
                     ("old_after", "fallback"), ("new_after", "fallback"),
                     ("new_frag2048", "old_frag2048"), ("new_layout", "new_frag2048"),
                     ("old_layout", "old_frag2048"), ("new_layout", "old_layout"),
                     ("new_layout", "library"), ("new_frag512", "new_frag2048"),
                     ("new_threads2", "new_frag2048"), ("new_threads32", "new_frag2048"),
                     ("new_threads64", "new_frag2048")]
    }
    plans["scaled"] = plans["linear"]
    for task, tests in plans.items():
        for i in (0, 1):
            path = folder / f"{task}{i}.jsonl.gz"
            if not path.exists():
                continue
            for r in read(path):
                if r["kind"] != "time":
                    continue
                for a, b in tests:
                    if {a, b} <= r["samples"].keys():
                        yield dict(task=task, run=i, op=r["op"], m=r["m"], n=r["n"],
                                   phase=r["phase"], **contrast(r, a, b))


def jit(folder):
    for tag in ("old", "new"):
        for i in (0, 1):
            path = folder / f"runtime_{tag}{i}.jsonl.gz"
            if not path.exists():
                continue
            rows = read(path)
            checks = {}
            for r in rows:
                if r["kind"] == "check":
                    checks[r["op"], r["arm"]] = r
                if r["kind"] != "time":
                    continue
                for arm in r["samples"]:
                    check = checks[r["op"], arm]
                    stats = check["outputs"]
                    rel = contrast(r, arm, "reference")
                    pr = contrast(r, arm, "before")
                    alt = contrast(r, arm, "after")
                    yield dict(version=rows[0]["packages"]["tilelang"], run=i, op=r["op"],
                               phase=r["phase"], arm=arm, us=pr["new_us"], reference_us=rel["base_us"],
                               relative=rel["ratio"], lo=rel["lo"], hi=rel["hi"],
                               before_us=pr["base_us"], vs_before=pr["ratio"],
                               lower=pr["lo"], upper=pr["hi"],
                               vs_after=alt["ratio"], after_lo=alt["lo"], after_hi=alt["hi"],
                               dtype="/".join(s["dtype"] for s in stats),
                               reference_dtype="/".join(s["reference_dtype"] for s in stats),
                               same_type=all(s["same_type"] for s in stats),
                               values_strict=all(s.get("values_strict", s["strict"]) for s in stats),
                               strict=all(s["strict"] for s in stats), loose=all(s["loose"] for s in stats),
                               finite=all(s["finite"] for s in stats),
                               wrong=sum(s["wrong"] for s in stats),
                               max_abs=max((s.get("max_abs", 0) for s in stats), default=0),
                               rel_l2=max((s.get("rel_l2", 0) for s in stats), default=0),
                               setup_s=check["setup_s"])


def scan(folder):
    for i in (0, 1):
        path = folder / f"scan{i}.jsonl.gz"
        if not path.exists():
            continue
        with (folder / "releases.csv").open() as f:
            info = {(r["version"], r["case"]): r for r in csv.DictReader(f) if r["sm"] == "80"}
        checks = {}
        for r in read(path):
            if r["kind"] == "check":
                checks[r["op"], r["arm"]] = r
            if r["kind"] != "time":
                continue
            for arm in r["samples"]:
                if arm == "library":
                    continue
                v, _, tag = arm.partition("_")
                op = tag or ("frag2048" if r["op"] == "logsumexp" else r["op"])
                correct = checks[r["op"], arm]
                resource = info[v, op]
                base = "library" if op != "layout" else v
                rel = contrast(r, arm, base)
                yield dict(version=v, run=i, case=op, us=rel["new_us"],
                           library_us=median(r["samples"]["library"]),
                           **{k: rel[k] for k in ("base", "ratio", "lo", "hi")},
                           **{k: resource[k] for k in ("serial_store", "tile_floats", "registers",
                                                       "stack_frame", "spill_stores", "spill_loads")},
                           **{k: correct[k] for k in ("strict", "max_abs", "rel_l2")})


def training(folder):
    for i in (0, 1):
        path = folder / f"training{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        assert not rows[1]["smoke"]
        docs = rows[1]["docs"]
        for n in (64, 320, 2048):
            group = [r for r in rows if r.get("tokens") == n]
            for site in ("emb", "ln"):
                for phase in ("random", "real", "full"):
                    full = phase == "full"
                    times = [r for r in group if r["kind"] == "time" and r["phase"] == phase
                             and (full or r["site"] == site)]
                    checks = [r for r in group if r["kind"] == "check" and r["phase"] == phase
                              and (r["arm"] if full else r["site"]) == site]
                    assert len(checks) == len(docs) == 16
                    for prep in ([None] if full else ["evict", "repeat"]):
                        records = [r for r in times if r["prep"] == prep]
                        assert [r["request"] for r in records] == docs

                        def samples(k):
                            return [median(r["samples"][k]) for r in records]
                        x, y = samples("inc" if full else "direct"), samples(site if full else "target")
                        rel, lo, hi = ratio(y, x)
                        aa, al, ah = ratio(samples("aa"), x) if full else (None, None, None)
                        yield dict(run=i, tokens=n, site=site, phase=phase, prep=prep,
                                   baseline_us=median(x), target_us=median(y), relative=rel,
                                   lo=lo, hi=hi, aa=aa, aa_lo=al, aa_hi=ah,
                                   passed=sum(r["ok" if full else "passed"] for r in checks),
                                   **{key: max(r[key] for r in checks) if full else None for key in
                                      ("loss_gap", "logits_l2", "gradient_l2", "worst_parameter_l2")},
                                   **{key: sum(r[key] for r in checks) if full else None for key in
                                      ("gradients_strict", "logits_strict")})


def boundary(folder):
    for i in (0, 1):
        path = folder / f"scoring{i}.jsonl.gz"
        if path.exists():
            for r in read(path):
                if r["kind"] == "boundary":
                    yield dict(run=i, **{k: v for k, v in r.items() if k not in ("kind", "s")})


def scoring(folder):
    for i in (0, 1):
        path = folder / f"scoring{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        docs = rows[1]["docs"]
        for n in (128, 2048):
            group = [r for r in rows if r.get("tokens") == n]
            decision, = [r for r in group if r["kind"] == "decision"]
            for phase in ("dev", "real", "full"):
                times = [r for r in group if r["kind"] == "time" and r["phase"] == phase]
                assert phase == "dev" or [t["request"] for t in times] == docs

                def samples(arm):
                    if phase == "dev":
                        return times[0]["samples"][arm]
                    return [median(t["samples"][arm]) for t in times]

                for arm in times[0]["samples"]:
                    x = samples(arm)
                    checks = [r for r in group if r["kind"] == "check"
                              and r["phase"] == phase and r["arm"] == arm]
                    assert len(checks) == len(times)
                    result = dict(run=i, tokens=n, phase=phase, arm=arm, us=median(x),
                                  admitted=arm in decision["admit"],
                                  valid=all(r["passed"] for r in checks),
                                  max_abs=max(r["max_abs"] for r in checks),
                                  log_softmax_error=max(r["log_softmax_error"] for r in checks))
                    for base in ("inc", "native", "compiled", "old_auto"):
                        med, lo, hi = ratio(x, samples(base))
                        result.update({base: med, base+"_lo": lo, base+"_hi": hi})
                    if phase == "dev":
                        assert abs(result["inc"]-decision["ratio"][arm]) < 1e-8
                    yield result


def edges(folder):
    for i in (0, 1):
        path = folder / f"edges{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        timing, = [r for r in rows if r["kind"] == "time"]
        for arm in timing["samples"]:
            checks = [r for r in rows if r["kind"] == "check" and r["arm"] == arm]
            assert len(checks) == 4
            version, _, method = arm.partition("_")
            yield dict(run=i, version=version, method=method or "library",
                       passed=all(r["passed"] for r in checks),
                       zero_padded=all(r["matches_zero_pad"] for r in checks),
                       **{r["input"]: r["error"] for r in checks},
                       **contrast(timing, arm, "library"))


def gradients(folder):
    for i in (0, 1):
        path = folder / f"gradient{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        for attention in ("sdpa", "eager"):
            for n in (64, 320, 2048):
                for arm in ("repeat", "layer_norm", "forward_only", "backward_only", "native_ulp", "embedding"):
                    g = [r for r in rows if r["kind"] == "gradient" and r["attention"] == attention
                         and r["tokens"] == n and r["arm"] == arm]
                    assert [r["request"] for r in g] == rows[1]["docs"]
                    points = sorted(g[0]["trace_gap"])
                    def local(r, name):
                        return r["trace_gap"][name] / max(1e-30, r["trace_norm"][name])
                    yield dict(run=i, attention=attention, tokens=n, arm=arm,
                               grad_median=median(r["relative"] for r in g),
                               grad_max=max(r["relative"] for r in g),
                               loss_gap=max(r["loss_gap"] for r in g),
                               logits_abs=max(r["logits_abs"] for r in g),
                               **{p: median(local(r, p) for r in g) for p in points})


def exhaustive(folder):
    for i in (0, 1):
        path = folder / f"fp16_{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        ref = rows[1]
        keys = ("reference_zero", "reference_finite_nonzero", "reference_inf")
        for r in rows[2:]:
            if r["kind"] != "bits":
                continue
            yield dict(run=i, swapped=ref["swapped"], pairs=ref["pairs"], arm=r["arm"],
                       bit_mismatches=r["mismatch"], mismatch_rate=r["mismatch"]/ref["pairs"],
                       numerical=r["numerical"], signed_zero=r["opposite_sign_zero"],
                       gate_values=r["gate_values"], first_gates=r["first_gates"],
                       **{k: ref[k] for k in keys}, **{"mismatch_"+k: r[k] for k in keys})


def attention(folder):
    for i in (0, 1):
        path = folder / f"attention{i}.jsonl.gz"
        if not path.exists():
            continue
        rows = read(path)
        for layer in (4, 5):
            for n in (64, 320, 2048):
                for arm in ("native", "efficient", "centered", "math"):
                    g = [r for r in rows if r["kind"] == "attention" and r["layer"] == layer
                         and r["tokens"] == n and r["arm"] == arm]
                    assert [r["request"] for r in g] == rows[1]["docs"]
                    yield dict(run=i, layer=layer, tokens=n, arm=arm, backend=g[0]["backend"],
                               peak=max(r["max_abs_row_max"] for r in g),
                               **{k: median(r[k] for r in g) for k in ("forward", "dq", "dk", "dv")})


def attention_control(folder):
    for i in (0, 1):
        path = folder / f"attention{i}.jsonl.gz"
        if path.exists():
            for r in read(path):
                if r["kind"] == "constant":
                    yield dict(run=i, **{k: v for k, v in r.items() if k not in ("kind", "s")})


def tables(root):
    for fn, key in [(pairs, "contrasts"), (jit, "runtimes"), (scan, "release_timings"),
                    (training, "training"), (scoring, "scoring"), (boundary, "tail_checks"),
                    (edges, "edge_checks"), (gradients, "gradients"), (exhaustive, "fp16_exhaustive"),
                    (attention, "attention"), (attention_control, "attention_control")]:
        data = list(fn(root))
        if data:
            save(root / f"{key}.csv", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    tables(cli.parse_args().out)
