"""Read the saved A100 and GH200 measurements used in project_assessment.md.

Run with Python 3. No CUDA, benchmark imports, or writes are needed.
These are descriptive comparisons. A timing row does not certify correctness.
"""

import csv
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
GPUS = {
    "A100": ("profile.A100-SXM4-40GB.csv", "NVIDIA_A100-SXM4-40GB"),
    "GH200": ("profile.GH200-480GB.csv", "NVIDIA_GH200_480GB"),
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def experiment(gpu, name):
    _, device = GPUS[gpu]
    return read_csv(ROOT / "experiments" / "results" / device / (name + ".csv"))


def profiles(gpu):
    filename, _ = GPUS[gpu]
    rows = read_csv(ROOT / "ViperBench" / "results" / filename)
    times = {}
    for r in rows:
        if r["size"] != "large" or r["kernel"] == "attention":
            continue
        if r["latency_ms"] == "ERROR":
            print("Excluded timing error", gpu, r["kernel"], r["impl"])
            continue
        key = r["kernel"], r["input_desc"]
        times.setdefault(key, {})[r["impl"]] = float(r["latency_ms"])
    return {
        (kernel, dsl, desc): arms["pytorch"] / arms[dsl]
        for (kernel, desc), arms in times.items()
        for dsl in ("triton", "tilelang") if dsl in arms
    }


def compare_profiles():
    print("Large non-attention profiles, speedup = PyTorch time / DSL time")
    a, g = profiles("A100"), profiles("GH200")
    keys = sorted(a.keys() & g.keys())
    print("Matched rows", len(keys))
    for dsl in ("triton", "tilelang"):
        subset = [k for k in keys if k[1] == dsl]
        print(dsl, len(subset), "medians A100 / GH200",
              *(f"{median(t[k] for k in subset):.2%}" for t in (a, g)))
    for k in keys:
        if (a[k] >= 1) != (g[k] >= 1):
            print("Parity changed", *k, f"{a[k]:.3f} -> {g[k]:.3f}")
    for src, dst, direction in ((a, g, "A100 -> GH200"), (g, a, "GH200 -> A100")):
        for threshold in (1.0, 0.95, 0.90):
            passing = [k for k in keys if src[k] >= threshold]
            lost = sum(dst[k] < threshold for k in passing)
            print(direction, f"threshold {threshold:.2f}, lost {lost}/{len(passing)}")


def compare_changes():
    print("\nPaired implementations in cliff_roofline.csv")
    changes = {}
    passing = []
    for gpu in GPUS:
        for r in experiment(gpu, "cliff_roofline"):
            key = r["kernel"], r["dsl"], r["shape"], r["dtype"]
            before, after = float(r["t_naive_ms"]), float(r["t_opt_ms"])
            changes.setdefault(key, {})[gpu] = before / after
            if float(r["t_lib_ms"]) >= after:
                passing.append((gpu, key[0], key[1], float(r["roofline_frac_opt"])))
    print("Paired changes", len(changes))
    for k, change in changes.items():
        a, g = change["A100"], change["GH200"]
        if (a > 1) != (g > 1):
            caveat = "(old path calls PyTorch)" if k[0] == "softmax" else ""
            print("Direction changed", *k[:3], f"A100 {a:.4f}x, GH200 {g:.4f}x", caveat)
    print("Optimized rows at or above parity", len(passing), "of", 2 * len(changes))
    for cutoff in (0.5, 0.6):
        flagged = [p for p in passing if p[-1] < cutoff]
        print(f"Additional flags at illustrative roofline cutoff {cutoff}", len(flagged), flagged)


def check_cases(gpu):
    print("\n", gpu)
    edge = experiment(gpu, "correctness_edge")
    print("Edge cases cover", sorted({r["kernel"] for r in edge if r["part"] == "edge"}))
    for r in experiment(gpu, "passes_but_slow"):
        print("Evaluator", r["kernel"], r["shape"], r["gate_correct_trials"], r["slowdown_x"])
    for r in experiment(gpu, "autotune_matmul"):
        if r["impl"] == "triton_autotune":
            print("Matmul", r["shape"], r["speedup_vs_plain"], r["e_vs_cublas"] + "% of cuBLAS")
    r = next(r for r in experiment(gpu, "mitigation_retime") if r["kernel"] == "logsumexp")
    lib, opt = float(r["pytorch_ms"]), float(r["optimized_ms"])
    ncu = {r["metric"]: float(r["value"]) for r in experiment(gpu, "ncu_summary")
           if r["target"] == "logsumexp_tilelang_opt_large"}
    local = sum(ncu[f"l1tex__t_bytes_pipe_lsu_mem_local_op_{op}.sum"] for op in ("ld", "st"))
    print(f"logsumexp, saved correctness {r['correct']}, PyTorch {lib} ms, optimized {opt} ms, "
          f"PyTorch/optimized {lib/opt:.5f}, optimized/PyTorch {opt/lib:.2f}, "
          f"{ncu['launch__registers_per_thread']:.0f} registers/thread, {local/1e9:.2f} GB local traffic")


if __name__ == "__main__":
    compare_profiles()
    compare_changes()
    for device in GPUS:
        check_cases(device)
