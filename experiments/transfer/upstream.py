"""Extract unmodified pinned inputs into a private cache without checking out a tree."""
import argparse
import subprocess
from pathlib import Path

from .design import HERE, CACHE, CASES, BY_CASE, read, sha, write

REGISTRY = HERE / "source_files.csv"
PATHS = {
    "ferrum": ["ferrum-cuda/src/kernel_launch.rs"],
    "luminal": ["crates/luminal_cuda_lite/src/"+s for s in ("kernels.rs", "ops/reduce_sum/mod.rs", "runtime.rs", "device.rs")],
    "locus": ["src/locus/backend/cuda/cuda_matvec.cu"],
    "scx": ["scx-gpu/kernels/normalize_log1p.cu", "scx-gpu/src/gpu_preprocess.rs"],
    "ggml": ["ggml/src/ggml-cuda/pool2d.cu", "ggml/src/ggml-cuda/pool2d.cuh"],
    "goai": ["backend/cuda/cuda_bridge.c"],
    "flash": ["flashinfer/jit/activation.py"] + ["include/flashinfer/"+s for s in
              ("activation.cuh", "math.cuh", "utils.cuh", "vec_dtypes.cuh", "exception.h")],
    "sgl": ["python/sglang/kernels/ops/layernorm/mhc.py","python/pyproject.toml"],
    "ort": ["onnxruntime/core/providers/cuda/reduction/reduction_"+s
            for s in ("functions.cu", "functions.h", "ops.cc")],
    "tona": ["engine/backends/cuda/kernels/deltanet.h"],
    "foundry": ["cuda/fc_cuda.c","cuda/fc_cuda.h","cuda_kernels/topk_logits.cu"],
}


def target(k, side):
    return CACHE/"upstream"/k/side


def file(k, side, index=0):
    return target(k,side)/PATHS[k][index]


def source(k, side, index=0):
    return file(k, side, index).read_text()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def extract(k, local=None):
    meta = BY_CASE[k]
    rev = meta["landing"]
    if local:
        repo = Path((local/k/"path").read_text().strip())
    else:
        repo = CACHE/"git"/k
        if not (repo / "HEAD").is_file():
            repo.mkdir(parents=True, exist_ok=True)
            git(repo, "init", "--bare", "--quiet")
            git(repo, "remote", "add", "origin", f'https://github.com/{meta["repo"]}.git')
            git(repo, "config", "remote.origin.promisor", "true")
            git(repo, "config", "remote.origin.partialclonefilter", "blob:none")
        git(repo, "fetch", "--no-tags", "--quiet", "--depth=2", "--filter=blob:none", "origin", rev)
    assert git(repo,"rev-parse",rev+"^1").decode().strip()==meta["parent"]
    for side,ref in [("old",meta["parent"]), ("new",rev)]:
        for path in PATHS[k]:
            blob = git(repo, "show", f"{ref}:{path}")
            f = target(k,side)/path
            f.parent.mkdir(parents=True, exist_ok=True)
            if f.exists():
                assert f.read_bytes()==blob, f
            else:
                f.write_bytes(blob)


def entries(k):
    return [dict(case=k, side=side, commit=BY_CASE[k][ref], path=path,
                 sha256=sha(target(k,side)/path))
            for side,ref in (("old","parent"), ("new","landing")) for path in PATHS[k]]


def check(k):
    current = entries(k)
    assert current == [t for t in read(REGISTRY) if t["case"]==k]
    return current


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    source_opt=arg.add_mutually_exclusive_group()
    source_opt.add_argument("--existing", type=Path, help="Directory of private per-case path pointers")
    source_opt.add_argument("--fetch", action="store_true")
    arg.add_argument("--save",action="store_true")
    opt=arg.parse_args()
    if opt.existing or opt.fetch:
        for k in CASES:
            print("Checking history", k,flush=True)
            extract(k,opt.existing)
    if opt.save:
        assert not REGISTRY.exists()
        write(REGISTRY, [v for k in CASES for v in entries(k)])
    print("Verified source files",sum(len(check(k)) for k in CASES))
