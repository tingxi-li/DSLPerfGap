"""Compile FlashInfer first-parent changes using original dispatchers and headers."""
import argparse
import ast
import concurrent.futures
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

from experiments.pilot.assets import digest
from .build import HERE, CACHE, RESULTS
from .design import read, write

REPO = Path(os.environ.get("MERGE_DATA", CACHE.parent)) / "flashinfer"
URL = "https://github.com/flashinfer-ai/flashinfer.git"
END = "7a651a1fefde573bf38eaef273a73d1f09815ef4"
OPS = {974: "top_p_renorm_probs", 1483: "top_p_renorm_probs",
       4733: "silu_and_mul", 5614: "silu_and_mul",
       6794: "apply_rope_pos_ids", 8935: "layernorm"}
CCCL = "16bd510c9b712e82b0ab6cbb630d8e29ba1f7116"
FLAGS = ["-O3", "-DNDEBUG", "-use_fast_math", "--expt-relaxed-constexpr",
         "--expt-extended-lambda", "-DFLASHINFER_ENABLE_F16", "-DFLASHINFER_ENABLE_BF16"]


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()


def generate():
    rows = []
    for p in OPS:
        h = git("log", "--first-parent", END, "--format=%H", "-1", "--fixed-strings",
                f"--grep=(#{p})")
        assert f"(#{p})" in git("show", "-s", "--format=%s", h)
        rows.append(dict(pr=p, url=f"https://github.com/flashinfer-ai/flashinfer/pull/{p}",
                         before=git("rev-parse", h+"^1"), after=h,
                         date=git("show", "-s", "--format=%cI", h), operation=OPS[p]))
    write(HERE/"dispatch.csv", rows)


def records():
    return {int(r["pr"]): r for r in read(HERE/"dispatch.csv")}


def folder(sha):
    return CACHE/"fi"/sha


def prepare(sha):
    dest = folder(sha)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/"READY").exists():
        return
    files = ["include/flashinfer", "csrc/renorm.cu", "csrc/norm.cu", "csrc/rope.cu"]
    for path in ["csrc/tvm_ffi_utils.h", "csrc/pytorch_extension_utils.h",
                 "flashinfer/jit/activation.py"]:
        if git("ls-tree", sha, path):
            files.append(path)
    with subprocess.Popen(["git", "-C", REPO, "archive", sha, "--", *files],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as arc:
            arc.extractall(dest, filter="data")
        if proc.wait():
            raise RuntimeError(sha)
    (dest/"READY").write_text(sha+"\n")


def body(sha, pr):
    src = folder(sha)
    name = OPS[pr]
    if name == "silu_and_mul":
        import jinja2
        text = (src/"flashinfer/jit/activation.py").read_text()
        const = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(text).body
                 if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
        return jinja2.Template(const["activation_templ"]).render(
            act_func_name="silu", act_func_def=const["silu_def_cu_str"])
    if name == "top_p_renorm_probs":
        return (src/"csrc/renorm.cu").read_text()
    # Isolate the indicated dispatcher verbatim. Other operators in this
    # translation unit may require architectures or data formats beyond sm80.
    unit, header = ("norm", "norm") if name == "layernorm" else ("rope", "pos_enc")
    text = (src/f"csrc/{unit}.cu").read_text()
    region = re.search(r"^void "+name+r"\(.*?^\}", text, re.S | re.M)[0]
    return (f'#include <flashinfer/{header}.cuh>\n#include "tvm_ffi_utils.h"\n'
            'using namespace flashinfer;\nusing tvm::ffi::Tensor;\n'+region+
            f'\nTVM_FFI_DLL_EXPORT_TYPED_FUNC({name}, {name});\n')


def path_for(pr, rev):
    return folder(records()[pr][rev])/"build"


def build(pr, rev):
    sha = records()[pr][rev]
    prepare(sha)
    work = path_for(pr, rev)
    work.mkdir(exist_ok=True)
    tag = f"fi_{pr}_{rev}"
    cu = work / "bench.cu"
    text = body(sha, pr)
    if not cu.exists() or cu.read_text() != text:
        cu.write_text(text)
    includes = [str(folder(sha)/d) for d in ("include", "csrc")]
    options = FLAGS.copy()
    if pr in (6794, 8935):
        hdr = REPO.parent/"cccl"
        assert subprocess.check_output(["git", "-C", hdr, "rev-parse", "HEAD"],
                                       text=True).strip() == CCCL
        assert CCCL in git("ls-tree", sha, "3rdparty/cccl")
        includes += [str(hdr/d) for d in ("cub", "thrust", "libcudacxx/include")]
        options += ["-DENABLE_BF16", "-DENABLE_FP8"]
    if pr in (974, 1483):
        options += ["-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
        from torch.utils.cpp_extension import load
        cpp = work/"bindings.cpp"
        code = ('#include <torch/extension.h>\n'
                'void top_p_renorm_probs(at::Tensor, at::Tensor, std::optional<at::Tensor>, double);\n'
                'PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("top_p_renorm_probs", &top_p_renorm_probs);}\n')
        if not cpp.exists() or cpp.read_text() != code:
            cpp.write_text(code)
        so = load(tag, [str(cpp), str(cu)], extra_include_paths=includes,
                  extra_cuda_cflags=options, build_directory=str(work), verbose=True).__file__
    else:
        from tvm_ffi import cpp
        os.environ["TVM_FFI_CUDA_ARCH_LIST"] = os.environ["TORCH_CUDA_ARCH_LIST"]
        so = cpp.build(tag, sources=[str(cu)], extra_include_paths=includes,
                       extra_cuda_cflags=options, build_directory=str(work))
    (work/"so.txt").write_text(str(so))
    print(sha, digest(cu), so)


def load(pr, side):
    from experiments.pilot.common import load_py
    work = path_for(pr, side)
    so = (work/"so.txt").read_text().strip()
    if pr in (974, 1483):
        mod = load_py(f"fi_{pr}_{side}", Path(so))
    else:
        import tvm_ffi
        mod = tvm_ffi.load_module(so)
    return getattr(mod, OPS[pr])


def call(arm):
    pr, side = arm
    sha = records()[pr][side]
    logs = CACHE/"build-logs"
    logs.mkdir(parents=True, exist_ok=True)
    dest = logs/f"fi-{pr}-{side}.log"
    start = time.perf_counter()
    with dest.open("w") as f:
        ret = subprocess.run([sys.executable, "-m", "experiments.merge.fi_build", "--one",
                              str(pr), side], env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                              MAX_JOBS="2"), stdout=f, stderr=subprocess.STDOUT)
    status = "ok" if ret.returncode == 0 else "error"
    elapsed = round(time.perf_counter()-start, 2)
    print(pr, side, status, elapsed, flush=True)
    w = path_for(pr, side)
    info = dict(pr=pr, side=side, sha=sha, status=status, wall_s=elapsed, src="", binary="")
    if ret.returncode == 0:
        info.update(src=digest(w/"bench.cu"), binary=digest(Path((w/"so.txt").read_text().strip())))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--one", nargs=2)
    p.add_argument("--only", nargs="+", type=int)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--parallel", type=int, default=3)
    args = p.parse_args()
    if args.one:
        build(int(args.one[0]), args.one[1])
    else:
        if not REPO.exists():
            subprocess.run(["git", "clone", "--no-checkout", "--no-tags",
                            "--single-branch", URL, REPO], check=True)
        if args.generate:
            generate()
        else:
            chain = set(git("rev-list", "--first-parent", END).splitlines())
            tasks = []
            for i in (args.only or OPS):
                r = records()[i]
                assert r["after"] in chain and git("rev-parse", r["after"]+"^1") == r["before"]
                tasks.extend([(i, rev) for rev in ("before", "after")])
            hdr = REPO.parent/"cccl"
            if set(args.only or OPS) & {6794, 8935} and not hdr.exists():
                subprocess.run(["git", "init", "-q", hdr], check=True)
                subprocess.run(["git", "-C", hdr, "fetch", "--depth=1",
                                "https://github.com/NVIDIA/cccl.git", CCCL], check=True)
                subprocess.run(["git", "-C", hdr, "checkout", "--detach", CCCL], check=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
                info = list(pool.map(call, tasks))
            if not args.only:
                RESULTS.mkdir(exist_ok=True, parents=True)
                write(RESULTS/"fi_builds.csv", info)
            assert all(r["status"] == "ok" for r in info)
