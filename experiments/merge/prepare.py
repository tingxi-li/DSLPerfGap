"""Recreate an isolated copy, fetch immutable inputs and prepare native builds.

Run with python -m experiments.merge.prepare. The copy and plan commands
need only the standard library. No clock changes or GPU timings in this file.
"""
import argparse
import csv
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from .build import HERE, RESULTS, CACHE

ROOT = HERE.parents[1]
PROJECTS = {
    "TensorRT-LLM": ("NVIDIA", "c7269ea93a473ed016904179d0592eba73a42d13"),
    "FlagGems": ("flagos-ai", "49c2abff9d579b2cc5ef2c1c9bdad34caab06b0d"),
    "vllm": ("vllm-project", "c15c67d0d6536253ce2c146f9007ef9ee03994ef"),
    "sglang": ("sgl-project", "e5af336a468a79a041fceb286edbeea79764640d"),
    "flashinfer": ("flashinfer-ai", "7a651a1fefde573bf38eaef273a73d1f09815ef4"),
    "Liger-Kernel": ("linkedin", "b8acbbef029e0ee1de00a2b04c4c858d924387cf"),
    "bitsandbytes": ("bitsandbytes-foundation", "43bbf8bdef94f0120dba1a7180fd4baa9e077f04"),
    "flash-linear-attention": ("fla-org", "c898686004183bd44ee31e6f0cd02cea4a109c20"),
    "onnxruntime": ("microsoft", "5f0b62cde54f59bdeac7978c9f9c12d0a4bc56db"),
    "llama.cpp": ("ggml-org", "237d04487aef89b40e1b564bda5843308ac71b48"),
}
PILOT = ("PROTOCOL.md", "PAGED.md", "CACHE.md", "EXTERNAL.md", "GROUPNORM.md",
         "matrix.csv", "extension.csv", "exclusions.csv", "sample.py", "assets.py",
         "train_assets.py", "common.py", "vision_assets.py", "external.py", "extension.py",
         "decode.py", "kv.py", "paged.py", "group_norm.py",
         "report.py", "model_report.py", "model.py", "locality.py")
MODELS = ("pilot.assets", "pilot.vision_assets", "merge.models", "merge.awq_assets",
          "merge.vmoba_assets", "merge.moe_assets", "merge.trace_assets", "merge.w8_assets", "merge.w8_data", "merge.zoo_assets", "merge.zoo_inputs",
          "merge.flat_assets", "merge.flat_catalog", "merge.family_assets", "merge.score_path_assets", "merge.snap_sources", "merge.gat_assets", "merge.gat_model", "merge.dispatch_trace_design", "merge.backend_design", "merge.nms_assets", "merge.nms_cap_plan", "merge.traffic_design",
          "merge.warper_assets","merge.coat_assets","merge.unflagged_assets","merge.bags_graphs")
FRAMEWORK_TARGETS = {
    "framework_build": ("framework_build", "--publish"),
    "fw_properties": ("fw_variant", "--kind", "properties"),
    "fw_geometry": ("fw_variant", "--kind", "geometry"),
    "fw_dispatch_build": ("fw_dispatch_build",),
    "bias_build": ("bias_build", "--build"),
    "pd_rank_build": ("pd_rank_build",),
    "unit_dispatch_build": ("unit_dispatch_build",),
    "soft_round_build": ("soft_round_build",),
    "soft_pad_build": ("soft_pad_build",),
    "soft_scope_build": ("soft_scope_build",),
}
BUILDS = ("build", "fi_build", "air_build", "pivot_build", "control_build", "host_build", "native_build", "awq_build",
          "kv_git_build", "bnb_build", "append_build", "moe_build", "moe_route_build", "binding_build",
          "w8_build", "int4_build", "radix_build", "radix_ci_build", "warp_build", "ggml_build", "ggml_scan_build",
          "transport_build", "split_build", "scaled_build", "topk_build", "topk_wide", "suite_build", "submit_build", "ort_build", "rollback_build",
          "zoo_build", "granule_build", "spread_build", "aten_build", "bounds_build", "lanes_build", "soft_build", "lm_extract", "snap_build", "dispatch_trace_source", "backend_source", "nms_build", "nms_parts", "bags_build", "segments_build", *FRAMEWORK_TARGETS)


def sources():
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or {"results", "attempts", "__pycache__"} & set(p.relative_to(HERE).parts):
            continue
        if p.is_symlink():
            raise RuntimeError(p)
        yield p
    for fn in PILOT:
        yield HERE.parent/"pilot"/fn
    # Only the inputs referenced by BRIDGE.md and LOCALITY.md. No out-of-scope jobs.
    older = HERE.parent/"pilot"/"results"
    for run in range(2):
        yield older/f"locality{run}.jsonl.gz"
    for model in ("qwen", "tiny"):
        for run in range(2):
            yield older/f"{model}{run}.jsonl.gz"
    with (HERE/"frame.csv").open() as f:
        for row in csv.DictReader(f):
            if row["series"] == "pilot" and row["status"] == "measured":
                for run in range(3):
                    yield older/"external"/f'{row["entry"].split("/")[1]}-{run}.jsonl.gz'


def copy(directory):
    """Keep the original Git object ID used by the logger, copy all working study files."""
    if directory is None:
        raise ValueError("copy requires a new --directory")
    dest = directory.resolve()
    if dest.exists() or HERE in dest.parents:
        raise ValueError("Destination must be new and outside experiments/merge")
    files = list(sources())
    subprocess.run(["git", "clone", "--local", "--no-checkout", "--quiet", ROOT, dest], check=True)
    for p in files:
        q = dest/p.relative_to(ROOT)
        q.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(p, q)
    print(len(files), "files copied to", dest)
    print("This is a measurement directory with no checkout. Do not stage or commit its contents.")


def check():
    if sys.flags.optimize:
        raise RuntimeError("Assertions must be active")
    if platform.python_version() != "3.12.3":
        print("Recorded Python 3.12.3, found", platform.python_version())
    for k in ("MERGE_DATA", "MERGE_CACHE", "PILOT_DATA", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST",
              "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CPATH", "GEMS_VENDOR"):
        if not os.getenv(k):
            raise RuntimeError("Source experiments/merge/env.sh first")
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.0"
    assert Path(os.environ["CPATH"], "cutlass", "cutlass.h").is_file()
    for k in ("nvcc", "cuobjdump", "ninja", "cmake", "c++", "git", "curl", "flock", "nvidia-smi"):
        assert shutil.which(k), k
    for exe, build in (("nvcc", "V12.8.93"), ("cuobjdump", "V12.8.90")):
        assert build in subprocess.check_output([exe, "--version"], text=True), exe
    pins = (HERE/"environment.txt").read_text().splitlines()
    for pin in pins:
        name, expected = pin.split("==")
        version = metadata.version(name)
        assert version == expected, (name, version, expected)
    data = Path(os.environ["MERGE_DATA"])
    for folder, name, version in (("ninja", "ninja", "1.11.1.4"), ("wan", "accelerate", "1.10.1")):
        entries = metadata.distributions(path=[str(data/folder)])
        assert {r.version for r in entries if r.name == name} == {version}, name
    graph_pins=(HERE/"pyg-requirements.txt").read_text().splitlines()
    by_name={d.name.lower().replace("_","-"):d.version for d in metadata.distributions(path=[str(data/"pyg")])}
    for pin in graph_pins:
        name,version=pin.split("==")
        assert by_name[name]==version,(name,by_name.get(name),version)
    from .zoo_assets import runtime
    additions=runtime()
    print(len(pins), "pins, three overlays, compiler tools and",len(additions),"ONNX pins checked")


def checkout(fetch):
    data = Path(os.environ["MERGE_DATA"])
    from .w8_build import CUTLASS
    headers = data/"cutlass"
    if fetch and not headers.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", "v3.9.2",
                        "https://github.com/NVIDIA/cutlass.git", headers], check=True)
    assert subprocess.check_output(["git","-C",headers,"rev-parse","HEAD"],text=True).strip() == CUTLASS
    for name, (org, revision) in PROJECTS.items():
        dest = data/name
        url = f"https://github.com/{org}/{name}.git"
        if fetch and not dest.exists():
            branch = ["--branch", "v1.17.0"] if name=="onnxruntime" else ["--no-tags"]
            subprocess.run(["git", "clone", "--single-branch", *branch, "--no-checkout",
                            url, dest], check=True)
        subprocess.run(["git", "-C", dest, "cat-file", "-e", revision+"^{commit}"], check=True)
        if name == "sglang":
            # The reviewed branch was squashed. The draft does not occur on main.
            from .review_fix_source import COMMITS
            cmd = ["git", "-C", dest]
            test = cmd+["cat-file", "-e", COMMITS["head"]+"^{commit}"]
            if fetch and subprocess.run(test,stderr=subprocess.DEVNULL).returncode:
                subprocess.run(cmd+["fetch","--no-tags","--no-write-fetch-head",
                                    url,"refs/pull/47410/head"], check=True)
            subprocess.run(test, check=True)
            # The two release commits are outside the single main-branch
            # clone. Pin commit IDs even when the associated tag moves.
            from .decode_history_source import PATHS, check as history_check
            for obj in PATHS.values():
                test = cmd+["cat-file","-e",obj+"^{commit}"]
                if fetch and subprocess.run(test,stderr=subprocess.DEVNULL).returncode:
                    subprocess.run(cmd+["fetch","--no-tags",url,obj],check=True)
                subprocess.run(test,check=True)
            history_check()
        if name == "vllm":
            with (HERE/"long_tags.csv").open() as f:
                for row in csv.DictReader(f):
                    obj = row["commit"]
                    cmd = ["git", "-C", dest]
                    test = cmd+["cat-file","-e",obj+"^{commit}"]
                    if fetch and subprocess.run(test,stderr=subprocess.DEVNULL).returncode:
                        subprocess.run(cmd+["fetch","--no-tags",url,obj], check=True)
                    subprocess.run(test, check=True)
        print(name, revision, flush=True)


def child(*args, capture=False):
    cmd = [sys.executable, "-u", *args]
    print("+", *cmd, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if any(name in args for name in ("experiments.merge.gat_assets","experiments.merge.gat_model")):
        env["PYTHONPATH"]=os.path.join(env["MERGE_DATA"],"pyg")+os.pathsep+env["PYTHONPATH"]
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None,
                            env=env)
    return result.stdout


def main(args):
    if args.action == "copy":
        return copy(args.directory)
    if args.action == "plan":
        print("Sources", *PROJECTS, "pytorch (first-parent and sparse objects)", "lmdeploy (first-parent)", "LightLLM (first parent and landed PR heads)", "pytorch/vision (five changes)", "FBGEMM (two bounds-check changes, one later benchmark and one reduction)", "OneFlow and Paddle (first-parent)", "Eigen and CUTLASS (pinned headers)", sep="\n  ")
        print("Assets", *MODELS, sep="\n  ")
        print("Build order", *BUILDS, sep="\n  ")
        return
    check()
    if args.action == "check":
        return
    if args.action == "models":
        for name in MODELS:
            child("-m", "experiments."+name, *(["--fetch"] if name in ("merge.coat_assets","merge.unflagged_assets","merge.bags_graphs") else []))
        return
    fw_only = args.action == "build" and args.only and set(args.only) <= set(FRAMEWORK_TARGETS)
    if not fw_only:
        checkout(args.action == "sources")
    if args.action in ("sources", "verify-sources") or not args.only or set(args.only) & set(FRAMEWORK_TARGETS):
        child("-m", "experiments.merge.framework_prepare", *(["--fetch"] if args.action=="sources" else []))
    if args.action in ("sources", "verify-sources"):
        child("-m", "experiments.merge.bags_source", *(["--fetch"] if args.action=="sources" else []))
        child("-m", "experiments.merge.bags_skew")
        child("-m", "experiments.merge.segments_source", *(["--fetch"] if args.action=="sources" else []))
        child("-m", "experiments.merge.light_frame", *(["--fetch"] if args.action=="sources" else []))
    if args.action == "sources":
        child("-m", "experiments.merge.nms_source")
    elif args.action == "verify-sources" or not args.only or {"nms_build","nms_parts"}.intersection(args.only):
        child("-c", "from experiments.merge.nms_source import bindings; bindings()")
    if args.action in ("sources", "verify-sources") or not args.only or {"lm_extract","dispatch_trace_source","backend_source"}.intersection(args.only):
        child("-m", "experiments.merge.lm_frame", *(["--fetch"] if args.action=="sources" else []))
    if args.action == "sources":
        child("-m", "experiments.merge.aten_frame", "--fetch")
    elif args.action == "verify-sources" or not args.only or {"aten_build","soft_build","bounds_build"}.intersection(args.only):
        child("-m", "experiments.merge.aten_frame")
    if args.action in ("sources", "verify-sources") or not args.only or "bounds_build" in args.only:
        child("-m", "experiments.merge.bounds_source", *(["--fetch"] if args.action=="sources" else []))
    if args.action in ("sources", "verify-sources") or not args.only or {"lanes_build","snap_build"}.intersection(args.only):
        child("-m", "experiments.merge.lanes_frame")
    if args.action == "sources":
        child("-c", "from experiments.pilot.assets import ensure_swe; ensure_swe(); "
                    "from experiments.pilot.external import harness; harness()")
        child("-m", "experiments.merge.snapshots")
        return
    if args.action == "verify-sources":
        return
    if not (ROOT/".git").exists():
        raise RuntimeError("A measurement copy requires its own Git HEAD")
    if list(RESULTS.rglob("*.jsonl.gz")) or (RESULTS/"tables").exists():
        raise FileExistsError("Archive present. Run prepare copy into an empty workspace first.")
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name in BUILDS:
        if args.only and name not in args.only:
            dependency = (name == "aten_build" and "soft_build" in args.only and not (RESULTS/"aten_builds.csv").exists())
            dependency |= (name == "framework_build" and bool(set(args.only) & set(FRAMEWORK_TARGETS))
                           and not (RESULTS/"framework_builds.csv").exists())
            dependency |= (name=="soft_pad_build" and "soft_scope_build" in args.only
                           and not (RESULTS/"fw_padguard_builds.csv").exists())
            if not dependency:
                continue
        if name in FRAMEWORK_TARGETS:
            mod, *options = FRAMEWORK_TARGETS[name]
            child("-m", "experiments.merge."+mod, *options)
            if name=="soft_round_build":
                child("-m", "experiments.merge.round_listing", "--capture")
        elif name == "build":
            output = child("-m", "experiments.merge.build", "--parallel", "3", capture=True)
            with (RESULTS/"builds.csv").open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "status", "wall_s"])
                for line in output.splitlines():
                    idx, status, elapsed = line.split()
                    assert status == "ok"
                    writer.writerow([int(idx), status, float(elapsed)])
        else:
            child("-m", "experiments.merge."+name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("copy", "plan", "check", "sources", "verify-sources",
                                      "models", "build"))
    p.add_argument("--directory", type=Path)
    p.add_argument("--only", nargs="+", choices=BUILDS, help="Restrict build targets")
    main(p.parse_args())
