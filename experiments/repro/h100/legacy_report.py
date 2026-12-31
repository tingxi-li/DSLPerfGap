"""Check legacy measurements offline. Keep errors and missing measurements visible."""
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

EX = Path(__file__).resolve().parents[2]
H100 = EX / "results/NVIDIA_H100_PCIe/legacy"
# Fields identifying a measurement, never fields that depend on a timing outcome.
KEYS = {
    "autotune_matmul": "shape impl M N K",
    "cliff_roofline": "kernel dsl dtype shape",
    **{f"conv_{mode}{size}": "filter stride groups shape impl"
       for mode in ("filters", "mitigation") for size in ("", "_large", "_small")},
    "correctness_edge": "part kernel impl case",
    "fp32_gemm": "arm",
    "fused_baselines": "kernel shape baseline",
    "mitigation_retime": "kernel",
    "passes_but_slow": "kernel dsl dtype shape",
    "significance": "kernel shape impl",
    "softmax_authoring": "M N",
    "tuning_shape_tradeoff": "kernel impl tune_small_shape tune_large_shape",
    "winograd_isolation": "measurement config impl",
}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index(rows, fields):
    keyed = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(keyed) == len(rows) > 0, fields
    return keyed


def experiments(folder, gpu, sm, graphics, memory, *, partial=False):
    inputs = {}
    for stem, fields in KEYS.items():
        if partial and not (folder / (stem + ".csv")).is_file():
            continue
        rows = read(folder / (stem + ".csv"))
        for r in rows:
            if stem != "mitigation_retime":
                assert r["gpu_name"] == gpu and r["sm"] == sm, (stem, r)
            if stem == "significance":
                assert (r["locked_gr_mhz"], r["locked_mem_mhz"]) == (graphics, memory)
        inputs[stem] = index(rows, fields)
    return inputs


def profiles(folder, slug):
    """Require that the tuned copy retains the original profile, including errors."""
    def profile(suffix):
        rows = read(folder / f"profile.{slug}{suffix}.csv")
        return index(rows, "kernel size impl")

    base, tuned = profile(""), profile(".tuned")
    assert len(base) == 132 and len(tuned) == 220
    assert all(tuned[k] == v for k, v in base.items())
    for (kernel, size, impl), r in tuned.items():
        assert r["input_desc"] == base[kernel, size, "pytorch"]["input_desc"]
        if impl in ("triton_tuned", "tilelang_tuned"):
            assert (kernel, size, impl.removesuffix("_tuned")) in base
        else:
            assert impl in ("pytorch", "triton", "tilelang") and (kernel, size, impl) in base
        if r["latency_ms"] != "ERROR":
            time = float(r["latency_ms"])
            assert math.isfinite(time) and time > 0
    # Recompute the untuned table from all available raw timings.
    elib = index(read(folder / f"elib.{slug}.csv"), "kernel size impl")
    expected = {}
    for key, r in base.items():
        kernel, size, impl = key
        ref = base[kernel, size, "pytorch"]["latency_ms"]
        if impl == "pytorch" or "ERROR" in (ref, r["latency_ms"]):
            continue
        x, y = float(ref), float(r["latency_ms"])
        expected[key] = (f"{x:.6g}", f"{y:.6g}", f"{x / y * 100:.2f}")
    assert expected == {k: (r["pytorch_ms"], r["dsl_ms"], r["elib_percent"])
                        for k, r in elib.items()}
    return tuned


def checks(folder):
    """The historical JSONs identify test cases only. They lack board metadata."""
    cases = {}
    for path in sorted(folder.glob("*.json")):
        if path.stem == "tuning_cache":
            continue
        record = json.loads(path.read_text())
        for i, case in enumerate(record["test_cases"]):
            cases[path.stem, i, case["name"]] = case["status"]
    return cases


def paired_profiles(a, h):
    assert a.keys() == h.keys()
    rows = []
    for k, size, impl in sorted(a):
        if impl == "pytorch":
            continue
        row = dict(kernel=k, size=size, impl=impl, input_desc=a[k, size, impl]["input_desc"])
        for name, data in (("a100", a), ("h100", h)):
            assert data[k, size, impl]["input_desc"] == row["input_desc"]
            x = data[k, size, "pytorch"]["latency_ms"]
            y = data[k, size, impl]["latency_ms"]
            row[name + "_pytorch_ms"] = x
            row[name + "_dsl_ms"] = y
            row[name + "_speedup"] = "" if "ERROR" in (x, y) else float(x) / float(y)
        rows.append(row)
    return rows


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    from archive import publish
    from progress import RUN, write

    for line in (H100 / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert sha256((H100 / path).read_bytes()).hexdigest() == digest, path
    a = experiments(EX / "results/NVIDIA_A100-SXM4-40GB", "NVIDIA A100-SXM4-40GB",
                    "sm_80", "1215", "1215")
    partial = (H100 / "audit/legacy-stop.txt").is_file()
    h = experiments(H100 / "experiments", "NVIDIA H100 PCIe", "sm_90", "825", "1593", partial=partial)
    counts = []
    for k in h:
        x, y = a[k].keys(), h[k].keys()
        counts.append(dict(experiment=k, a100=len(x), h100=len(y), matched=len(x & y),
                           missing=json.dumps(sorted(x-y)), extra=json.dumps(sorted(y-x))))
        if x != y:
            print("Inspect unmatched inputs", counts[-1])
    vb = EX.parent / "ViperBench/results"
    local = H100 / "ViperBench"
    old, new = checks(vb), checks(local)
    if partial:
        old = {k: v for k, v in old.items() if (local / (k[0] + ".json")).is_file()}
    matched = [dict(test=k, index=i, case=name, status=new.get((k, i, name), "MISSING"),
                    archived_case=int((k, i, name) in old)) for k, i, name in sorted(old.keys() | new.keys())]
    pairs = [] if partial else paired_profiles(profiles(vb, "A100-SXM4-40GB"), profiles(local, "H100-PCIe"))
    products = []
    for name, rows in (("coverage", counts), ("correctness", matched), ("profiles", pairs)):
        if not rows:
            continue
        p = RUN / "audit" / f"legacy_{name}.csv"
        write(p, rows)
        products.append((p, Path("audit") / (name + ".csv")))
    publish(H100, products, "AUDIT_SHA256SUMS")
    print("Experiment rows matched", sum(r["matched"] for r in counts))
    print("Test cases", Counter(r["status"] for r in matched))
    if pairs:
        print("Paired profile rows", sum(r["a100_speedup"] != "" and r["h100_speedup"] != "" for r in pairs))


if __name__ == "__main__":
    main()
