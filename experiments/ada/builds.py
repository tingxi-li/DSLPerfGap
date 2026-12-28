"""Run the SM89 build plan without making a GPU visible to any build process."""
from argparse import ArgumentParser
import csv
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys

from experiments.merge.build import CACHE, NATIVE, RESULTS
from experiments.merge.prepare import BUILDS, FRAMEWORK_TARGETS, check

CORE = BUILDS[:BUILDS.index("ggml_scan_build") + 1]
MATCHED = ("ort_build", "lanes_build", "bags_build", "segments_build", "mapping_build")
FULL = tuple(m for m in BUILDS if m != "unit_dispatch_build") + ("mapping_build",)
GROUPS = {"full": FULL, "core": CORE, "matched": MATCHED}
LINK_RUNTIME = ("radix_build", "radix_ci_build", "warp_build", "scaled_build", "ggml_build",
                "ggml_scan_build", "topk_build", "topk_wide", "suite_build", "submit_build", "host_build")


def receipt(output, path):
    """Check the full inventory of released native tasks before writing the receipt."""
    records = []
    for line in output.splitlines():
        idx, status, elapsed = line.split()
        assert status == "ok" and float(elapsed) > 0, line
        records.append((int(idx), status, float(elapsed)))
    assert sorted(r[0] for r in records) == sorted(NATIVE)
    buf = StringIO()
    out = csv.writer(buf)
    out.writerow(("id", "status", "wall_s"))
    out.writerows(records)
    if path.exists():
        assert path.read_bytes() == buf.getvalue().encode()
    else:
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())


def build(name, jobs):
    module, *opts = FRAMEWORK_TARGETS.get(name, (name,))
    if name == "build":
        opts = ["--parallel", str(jobs)]
    if name == "framework_build":
        opts += ["--jobs", str(jobs)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MAX_JOBS=str(jobs))
    if name in LINK_RUNTIME:
        paths = [str(Path(env["CUDA_HOME"]) / "lib64"), env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(bool, paths))
    cmd = [sys.executable, "-u", "-m", "experiments.merge." + module, *opts]
    print("Building", name, *opts, flush=True)
    ret = subprocess.run(cmd, env=env, check=True, text=True, stdout=subprocess.PIPE if name == "build" else None)
    if name == "build":
        receipt(ret.stdout, RESULTS / "builds.csv")
    if name == "soft_round_build":
        subprocess.run([*cmd[:3], "experiments.merge.round_listing", "--capture"], env=env, check=True)
    print("Completed", name, flush=True)


def native_programs(cache=CACHE):
    """Resolve all external test runners under the actual job environment."""
    from .dispatch import native_libraries
    from .products import GGML
    jobs = {}
    for arm in ("new", "old"):
        for key, binary in GGML.items():
            path = cache / "llama-graphs" / arm / "build/bin" / binary
            jobs[path] = "submit/sub" if key == "executable" else "topk/perf"
        for stem, panel in (("million", "scaled/tests"), ("cases", "radix/functional")):
            for size in (8, 16):
                jobs[cache / "cccl/unit" / f"{stem}_{arm}_{size}"] = panel
    for program, panel in jobs.items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        native_libraries(panel, env)
        info = subprocess.check_output(["ldd", "-r", program], env=env, stderr=subprocess.STDOUT, text=True)
        if "not found" in info or "undefined symbol" in info:
            raise RuntimeError(f"Unresolved dependencies in {program}\n{info}")
    print("Resolved CUDA libraries for", len(jobs), "native executables")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=GROUPS)
    cli.add_argument("--only", nargs="+", choices=FULL)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--run", action="store_true")
    opt = cli.parse_args()
    stages = GROUPS[opt.group]
    if opt.only and not set(opt.only) <= set(stages):
        cli.error("Selection contains jobs outside the requested build plan")
    stages = [s for s in stages if not opt.only or s in opt.only]
    if not opt.run:
        print(*stages, sep="\n")
        return
    if not __debug__ or opt.jobs < 1 or "experiments.ada.guard" not in (RESULTS.parent / "locked.sh").read_text():
        cli.error("Use the staged tree with assertions enabled and at least one build job")
    check()
    if any(RESULTS.rglob("*.jsonl.gz")) or (RESULTS / "tables").exists():
        cli.error("Start builds before measurements in a fresh SM89 copy")
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in stages:
        build(name, opt.jobs)
    if opt.group == "full" and not opt.only:
        native_programs()


if __name__ == "__main__":
    main()
