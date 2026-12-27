"""Build historical FlashInfer append APIs, preserving both launchers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

from experiments.pilot.assets import digest
from .build import CACHE, HERE, RESULTS
from .design import read
from .fi_build import REPO, FLAGS, git, END
from .stats import write_csv

CCCL = "876867684f7fac130e0f5911236e0a92a970d4fd"
INCLUDE = REPO.parent/"cccl-append"
VERSIONS = {588:"e15f7c984bc4152c0b65cfec916ace37c98668cd",
            3524:"c27cb0e5b06818cffb609bd53b204560ec27d281"}


def rev(pr, side):
    assert side in ("old","new")
    return VERSIONS[pr] if side=="new" else git("rev-parse", VERSIONS[pr]+"^1")


def work(pr, side):
    return CACHE/"append"/f"{pr}_{side}"


def build(pr, side):
    sha = rev(pr, side)
    root = work(pr, side)
    root.mkdir(exist_ok=True, parents=True)
    paths = ["include/flashinfer"]
    paths += (["python/csrc/page.cu","python/csrc/pytorch_extension_utils.h",
               "python/flashinfer/page.py","benchmarks/bench_append_paged_kv_cache.py"]
              if pr==588 else ["csrc/page.cu","csrc/tvm_ffi_utils.h"])
    with subprocess.Popen(["git","-C",REPO,"archive",sha,"--",*paths], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as arc:
            arc.extractall(root,filter="data")
        assert proc.wait()==0
    tag=f"append_{pr}_{side}"
    flags=FLAGS.copy()
    includes=[str(root/"include")]
    if pr==588:
        from torch.utils.cpp_extension import load
        if side=="new":
            src=(root/"python/flashinfer/page.py").read_text()
            aux=src[src.index("@triton.jit"):src.index("def append_paged_kv_cache(")]
            (root/"convert.py").write_text(
                "from typing import Tuple\nimport torch\nimport triton\nimport triton.language as tl\n"+aux)
        source=root/"python/csrc/page.cu"
        includes.append(str(source.parent))
        flags += ["-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                  "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
        cpp=root/"bind.cpp"
        fun=re.search(r"^void append_paged_kv_cache\(.*?\) \{",source.read_text(),re.S|re.M)[0][:-2]
        cpp.write_text('#include <torch/extension.h>\n'+fun+
                       ';\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("append", &append_paged_kv_cache);}\n')
        so=load(tag,[str(cpp),str(source)], extra_include_paths=includes,
                extra_cuda_cflags=flags,build_directory=str(root),verbose=True).__file__
    else:
        from tvm_ffi import cpp
        assert CCCL in git("ls-tree",sha,"3rdparty/cccl")
        includes += [str(root/"csrc"),*(str(INCLUDE/k) for k in ("cub","thrust","libcudacxx/include"))]
        flags += ["-DENABLE_BF16"]
        src=(root/"csrc/page.cu").read_text()
        prefix=src[:src.index("void append_paged_kv_cache(")]
        fn=re.search(r"^void append_paged_mla_kv_cache\(.*?^\}",src,re.S|re.M)[0]
        source=root/"mla.cu"
        source.write_text(prefix+fn+"\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(append, append_paged_mla_kv_cache);\n")
        os.environ["TVM_FFI_CUDA_ARCH_LIST"]=os.environ["TORCH_CUDA_ARCH_LIST"]
        so=cpp.build(tag,sources=[str(source)],extra_include_paths=includes,
                     extra_cuda_cflags=flags,build_directory=str(root))
    (root/"so.txt").write_text(str(so))
    (root/"source.txt").write_text(str(source))


def paths(pr,side):
    root=work(pr,side)
    return [Path((root/(name+".txt")).read_text().strip()) for name in ("so","source")]


def load(pr,side):
    from experiments.pilot.common import load_py
    row,=[r for r in read(RESULTS/"append_builds.csv") if r["pr"]==str(pr) and r["side"]==side]
    so,source=paths(pr,side)
    assert digest(so)==row["binary"] and digest(source)==row["source"]
    if pr==588:
        return load_py(f"append_{pr}_{side}",so).append
    import tvm_ffi
    return tvm_ffi.load_module(str(so)).append


def convert():
    from experiments.pilot.common import load_py
    return load_py("append_588_convert", work(588,"new")/"convert.py")


def one(point):
    pr,side=point
    start=time.perf_counter()
    path=CACHE/"build-logs"/f"append-{pr}-{side}.log"
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w") as f:
        child=subprocess.run([sys.executable,"-m","experiments.merge.append_build","--one",str(pr),side],
                             env=dict(os.environ,CUDA_VISIBLE_DEVICES="",MAX_JOBS="2"),
                             stdout=f,stderr=subprocess.STDOUT)
    row=dict(pr=pr,side=side,sha=rev(pr,side),elapsed_s=time.perf_counter()-start,status=child.returncode)
    if not child.returncode:
        so,source=paths(pr,side)
        row.update(binary=digest(so),source=digest(source),header=digest(work(pr,side)/"include/flashinfer/page.cuh"))
    print(row,flush=True)
    return row


def main():
    if not (INCLUDE/".git").is_dir():
        subprocess.run(["git","init","-q",INCLUDE],check=True)
    if subprocess.run(["git","-C",INCLUDE,"cat-file","-e",CCCL],stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git","-C",INCLUDE,"fetch","--depth=1","--no-tags",
                        "https://github.com/NVIDIA/cccl.git",CCCL],check=True)
        subprocess.run(["git","-C",INCLUDE,"checkout","--detach",CCCL],check=True)
    assert subprocess.check_output(["git","-C",INCLUDE,"rev-parse","HEAD"],text=True).strip()==CCCL
    lineage=git("rev-list","--first-parent",END).splitlines()
    assert all(sha in lineage for sha in VERSIONS.values())
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,[(pr,side) for pr in VERSIONS for side in ("old","new")]))
    write_csv(RESULTS/"append_builds.csv",rows)
    assert all(not r["status"] for r in rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--one",nargs=2)
    args=p.parse_args()
    if args.one:
        build(int(args.one[0]),args.one[1])
    else:
        main()
