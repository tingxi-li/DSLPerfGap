"""Run the two earlier, independent studies on H100 under the same GPU guard."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from run import RUN, STATE, event, guard, hardware

PY = sys.executable
EARLY = RUN / "early"
LEGACY = RUN / "legacy"
ALT = RUN / "pilot-alt"
VISION = RUN / "assets/vision/deps"
OUT = EARLY / "experiments/pilot/results"
VB = LEGACY / "ViperBench"
TRITON_CHECKS = RUN / "viper-triton"
EX = LEGACY / "experiments"
EMBEDDING = """import os,runpy,sys
from pathlib import Path
sys.path.insert(0, "ViperBench")
import test_utils
test_utils.RESULTS_DIR = Path(os.environ["PILOT_OUT"])
runpy.run_path("ViperBench/embedding/test.py",run_name="__main__")
"""
# Use the PCIe column of the NVIDIA H100 whitepaper (p. 20) and PB-11133,
# not the generic H100 HBM3 entry. These are nameplate, not 825 MHz, peaks.
ROOFLINE = """import exp_cliff_roofline as c
c.PEAKS = {"H100_PCIE": dict(memory=2.00e12,compute_fp16=756e12,
    note="H100 PCIe 80 GB, rated 2 TB/s and 756 TFLOP/s dense FP16 Tensor Core. Measurements at 825 MHz."),
    **c.PEAKS}
c.main()
"""


@dataclass(frozen=True)
class Task:
    name: str
    cwd: Path
    args: tuple
    stack: str = ""
    runtime: bool = False
    capture: str = ""

    def command(self):
        return [PY, "-u", *map(str, self.args)]


def legacy():
    yield Task("correctness", LEGACY, ("ViperBench/run_all.py",))
    for name in ("fp32_gemm", "correctness_edge", "conv_filters", "fused_baselines",
                 "winograd_isolation", "autotune_matmul", "significance", "passes_but_slow",
                 "cliff_roofline", "softmax_authoring"):
        file = "exp_" + name + ".py"
        if name == "conv_filters":
            # The two unsuffixed A100 CSVs contain the 2x32x16x16 checks.
            yield Task("conv_filters_smoke", EX, (file, "--smoke"))
            yield Task("conv_mitigation_smoke", EX, (file, "--smoke", "--mitigation"))
            for size in ("small", "large"):
                for mitigation in (False, True):
                    options = ("--mitigation",) if mitigation else ()
                    label = "mitigation" if mitigation else "filters"
                    yield Task(f"conv_{label}_{size}", EX, (file, "--shape", size, *options))
        elif name == "significance":
            # The script only queries the clocks. Both flags set expected readbacks.
            yield Task(name, EX, (file, "--lock-gr-mhz", 825, "--lock-mem-mhz", 1593,
                                  "--lock-tolerance-pct", 0))
        elif name == "cliff_roofline":
            yield Task(name, EX, ("-c", ROOFLINE))
        else:
            yield Task(name, EX, (file,))
    yield Task("torch_triton", VB, ("benchmark.py",), ".")
    yield Task("tilelang", VB, ("benchmark_tilelang.py",), ".", capture="profile.H100-PCIe.csv")
    yield Task("elib", EX, ("compute_elib.py", VB / "results/profile.H100-PCIe.csv",
                            "--out", VB / "results/elib.H100-PCIe.csv"))
    yield Task("mitigation_retime", EX, ("repro/retime_mitigation.py",))
    yield Task("sweep", VB, ("-m", "tuning.sweep", "--all"), ".")
    yield Task("tuned", VB, ("benchmark_tuned.py",), ".", capture="profile.H100-PCIe.tuned.csv")
    yield Task("tuning_shape_tradeoff", EX, ("exp_tuning_shape_tradeoff.py",))
    yield Task("triton_correctness", TRITON_CHECKS, ("run_all.py",))


def pilot():
    def task(name, *args, stack="", runtime=False, out=OUT):
        tag = "-".join(map(str, (name, *args))).replace("--", "")
        return Task(tag, EARLY, ("-m", "experiments.pilot." + name, *args, "--out", out),
                    str(stack), runtime)
    for suffix, stack in (("", ""), ("_new", str(ALT))):
        yield Task("embedding_check" + suffix, EARLY,
                   ("-m", "experiments.pilot.embedding_check", OUT / ("embedding" + suffix + ".json")), stack)
    yield Task("embedding_viper", EARLY, ("-c", EMBEDDING))
    for n in range(2):
        yield task("reductions", "--run", n)
    for n in range(2):
        for model in ("qwen", "tiny"):
            yield task("model", "--model", model, "--run", n)
    for name in ("version_test", "release_test", "linear", "legacy", "ln_probe",
                 "store_probe", "locality", "linear_scaled", "training", "rounding",
                 "gradient", "fp16", "edges", "scoring", "attention_check"):
        for n in range(2):
            yield task(name, "--run", n)
    for key in ("old0", "new0", "new1", "old1"):
        spec = task("runtime", "--run", int(key[-1]), stack=ALT if key.startswith("new") else "", runtime=True)
        yield Task("runtime-" + key, EARLY, spec.args, spec.stack, True)
    for n in range(3):
        yield task("external", "--run", n, out=OUT / "external")
    for name in ("group_norm", "vision", "paged", "decode", "diagnose", "shapes", "kv"):
        for n in range(2):
            yield task(name, "--run", n, stack=VISION if name in ("vision", "shapes") else "")
    for name in ("extension", "pad_probe", "awq", "specialize", "fixed"):
        for n in range(2 if name == "specialize" else 3):
            yield task(name, "--run", n, out=OUT / name if name in ("extension", "fixed") else OUT)
    yield task("literals", "--collect")
    for n in range(3):
        for mode in (("vary", "repeat") if n == 1 else ("repeat", "vary")):
            yield task("repeated", "--run", n, "--mode", mode)
    yield task("budget", out=OUT / "budget")
    for n in range(3):
        yield task("alarm", "--run", n)
    yield task("verify", "--write", "--recompute")
    yield task("figures")


def environment(study, task):
    cache = RUN / ("early-cache" if study == "pilot" else "legacy-cache")
    env = dict(os.environ, PYTHONPATH=task.stack, PILOT_ALT=str(ALT), PILOT_VISION=str(VISION),
               PILOT_OUT=str(OUT), PYTHON=PY, GIT_CEILING_DIRECTORIES=str(RUN),
               TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
               TORCH_EXTENSIONS_DIR=str(cache / "ext"), RAYON_NUM_THREADS="4", OMP_NUM_THREADS="2")
    env.pop("CPATH", None)
    env.pop("_LSE_REEXEC", None)
    if task.runtime:
        env["_LSE_REEXEC"] = "1"
    return env


def measure(study, task, log):
    """Observe clocks in the parent. Child programs keep their original timing loops."""
    import pynvml as nv
    from run import BOARD

    clocks = log.parent / "clocks" / log.with_suffix(".csv").name
    clocks.parent.mkdir(exist_ok=True)
    alerts = 0
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByUUID(BOARD)
        with clocks.open("x", newline="") as data, log.open("x") as stream:
            writer = csv.writer(data, lineterminator="\n")
            writer.writerow(("unix_ns", "graphics_mhz", "sm_mhz", "memory_mhz", "power_mw", "temp_c"))

            def sample():
                nonlocal alerts
                actual = tuple(nv.nvmlDeviceGetClockInfo(gpu, k) for k in
                               (nv.NVML_CLOCK_GRAPHICS, nv.NVML_CLOCK_SM, nv.NVML_CLOCK_MEM))
                writer.writerow((time.time_ns(), *actual, nv.nvmlDeviceGetPowerUsage(gpu),
                                 nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU)))
                data.flush()
                alerts += actual != (825, 825, 1593)

            sample()
            with subprocess.Popen(task.command(), cwd=task.cwd, env=environment(study, task),
                                  stdout=stream, stderr=subprocess.STDOUT) as process:
                while True:
                    try:
                        code = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        sample()
                    else:
                        sample()
                        return code, alerts
    finally:
        nv.nvmlShutdown()


def run(study, jobs):
    if study == "pilot" and not (OUT / "generated_cuda.tar.gz").is_file():
        raise FileNotFoundError("Pilot code generation must finish first")
    if study == "legacy" and not (LEGACY / "AKO4ALL/results/optimized/matmul_triton.py").is_file():
        raise FileNotFoundError("Prepare the independent legacy copy first")
    logs = RUN / "logs" / study
    logs.mkdir(parents=True, exist_ok=True)
    errors = []
    for task in jobs:
        ident = study + "-" + task.name
        marker = STATE / (ident + ".ok")
        cmd = task.command()
        if marker.exists() and json.loads(marker.read_text()) == cmd:
            continue
        if task.name == "triton_correctness":
            from triton_checks import prepare
            prepare(RUN)
        log = logs / f"{task.name}.{time.time_ns()}.log"
        hardware()
        event("begin", ident, command=cmd, log=log.name)
        start = time.monotonic()
        code, alerts = measure(study, task, log)
        hardware()
        details = dict(log=log.name, seconds=round(time.monotonic() - start, 2))
        if code or alerts:
            event("error", ident, code=code, clock_alerts=alerts, **details)
            errors.append(ident)
            continue
        if task.capture:
            path = VB / "results/profile.csv"
            target = path.with_name(task.capture)
            if not path.is_file() or target.exists():
                event("error", ident, reason="inspect profile outputs", **details)
                errors.append(ident)
                continue
            shutil.copy2(path, target)
        marker.write_text(json.dumps(cmd))
        event("end", ident, **details)
    return errors


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("legacy", "pilot"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--only", nargs="+")
    a = parser.parse_args()
    jobs = list(pilot() if a.study == "pilot" else legacy())
    assert len({j.name for j in jobs}) == len(jobs)
    if a.only:
        jobs = [j for j in jobs if j.name in a.only]
        if len(jobs) != len(a.only):
            parser.error("Unknown task")
    if not a.run:
        for task in jobs:
            print(task.name, shlex.join(task.command()).replace("\n", " "))
        return
    if a.study == "legacy" and (STATE / "skip-legacy").is_file():
        print("Legacy benchmarks excluded from the remaining run.")
        return
    guard()
    STATE.mkdir(exist_ok=True)
    errors = run(a.study, jobs)
    if errors:
        raise SystemExit(f"Inspect earlier study tasks {errors}")


if __name__ == "__main__":
    main()
