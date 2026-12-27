"""Compare host build switches and static SASS of TensorRT-LLM #6818 controls."""
import ast
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

from .build import CACHE, HERE, RESULTS, ENTRIES, entries
from .design import read
from .stats import write_csv

SHA = "c7269ea93a473ed016904179d0592eba73a42d13"
REMOTE = "https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/"+SHA+"/"
TEMP = CACHE/"host"
BINS = {"task": "custom_moe_routing_pr6818", "probe": "routing_control_probe", "release": "routing_control_release"}


def out(*args, env=None):
    return subprocess.check_output(args, env=env, text=True).strip()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pinned():
    directory = Path(os.environ.get("MERGE_DATA", CACHE.parent))/"trt-source"
    directory.mkdir(exist_ok=True, parents=True)
    texts = {}
    for record in read(HERE/"host_files.csv"):
        path = record["path"]
        src = directory/Path(path).name
        if not src.exists():
            with urlopen(REMOTE+path, timeout=60) as r:
                raw = r.read()
            checked = subprocess.check_output(["git", "hash-object", "--stdin"], input=raw).decode().strip()
            assert checked == record["blob"]
            src.write_bytes(raw)
        assert out("git", "hash-object", src) == record["blob"]
        texts[src.name] = src.read_text()
    return texts


def check_default(content):
    # Distinguish the upstream requested build mode from the local flag mapping.
    source = content["build_wheel.py"]
    tree = ast.parse(source)
    arg, = [r for r in ast.walk(tree) if isinstance(r, ast.Call) and r.args
            and isinstance(r.args[0], ast.Constant) and r.args[0].value == "--build_type"]
    default, = [ast.literal_eval(k.value) for k in arg.keywords if k.arg == "default"]
    assert default == "Release" and '-DCMAKE_BUILD_TYPE="{build_type}"' in source
    assert "sync_check_cuda_error(stream);" in content["customMoeRoutingKernels.cu"]
    assert "num_experts > 128 or self.top_k > 8" in content["routing.py"]
    root = TEMP/"minimal"
    root.mkdir(exist_ok=True, parents=True)
    (root/"CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.25)\nproject(check LANGUAGES CUDA)\n')
    out("cmake", "-S", root, "-B", root/"test", "-DCMAKE_CUDA_ARCHITECTURES=80",
        "-DCMAKE_BUILD_TYPE="+default, "-DCMAKE_CUDA_COMPILER="+str(Path(os.environ["CUDA_HOME"])/"bin/nvcc"))
    flags, = [x.partition("=")[2].strip() for x in (root/"test/CMakeCache.txt").read_text().splitlines()
              if x.startswith("CMAKE_CUDA_FLAGS_RELEASE:STRING=")]
    return dict(merged=SHA, requested=default, cmake=out("cmake","--version").splitlines()[0],
                cuda_release_flags=flags, minimal_ndebug=int("-DNDEBUG" in flags.split()),
                compiler=out("c++","--version").splitlines()[0])


def functions(text):
    result = []
    for start in ("inline std::optional<bool> isCudaLaunchBlocking()", "inline bool doCheckError("):
        assert text.count(start) == 1
        pos = text.index(start)
        result.append(text[pos:text.index("\n}", pos)+2])
    return "\n".join(result)


def bits():
    rows = []
    task = functions((ENTRIES/entries()[8]/"target.py").read_text())
    for label, name in BINS.items():
        root = CACHE/"ext/8/TORCH_EXTENSIONS_DIR"/name
        flags, = [ln for ln in (root/"build.ninja").read_text().splitlines() if ln.startswith("cuda_cflags = ")]
        assert "-O3" in flags.split() and "compute_80,code=sm_80" in flags
        so = root/(name+".so")
        cu = root/"cuda.cu"
        assert functions(cu.read_text()) == task
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", so])
        rows.append(dict(arm=label, file=so.name, digest=digest(so), translation_unit=digest(cu),
                         ndebug=int("-DNDEBUG" in flags.split()), functions=sass.count(b"Function :"),
                         bytes=len(sass), sass=sha256(sass).hexdigest()))
    assert len({x["sass"] for x in rows}) == 1 and rows[0]["functions"] > 0
    return rows, task


def evaluate(source, code):
    inner = """#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
using cudaStream_t = bool;
bool isCapturing(cudaStream_t active) { return active; }
"""
    main = """
int main(){
 for(int i=0;i<2;i++){
    auto env = isCudaLaunchBlocking();
    std::cout << (env ? int(*env) : -1) << " " << doCheckError(false)
              << " " << doCheckError(true) << std::endl;
 }
}
"""
    src = TEMP/(source+".cpp")
    src.write_text(inner+code+main)
    for release in (0, 1):
        exe = TEMP/(source+str(release))
        out("c++", "-std=c++17", "-O3", "-DNDEBUG" if release else "-UNDEBUG", src, "-o", exe)
        for value in ("unset", "0", "1"):
            env = os.environ.copy()
            env.pop("CUDA_LAUNCH_BLOCKING", None)
            if value != "unset":
                env["CUDA_LAUNCH_BLOCKING"] = value
            first, second = out(exe, env=env).splitlines()
            assert first == second
            seen, direct, capture = map(int, first.split())
            yield dict(source=source, guard=sha256(code.encode()).hexdigest(), ndebug=release,
                       env=value, helper_reads=seen, direct=direct, capture=capture)


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="")
    content = pinned()
    meta = check_default(content)
    bins, release_task = bits()
    checks = [r for label, code in (("git",functions(content["cudaUtils.h"])), ("task",release_task))
              for r in evaluate(label,code)]
    write_csv(RESULTS/"host_default.csv", [meta])
    write_csv(RESULTS/"host_binaries.csv", bins)
    write_csv(RESULTS/"host_guards.csv", checks)
    print(meta, bins[0]["sass"], len(checks))
