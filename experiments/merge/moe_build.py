"""Build exactly the activation, alignment, and sum modules used by two vLLM changes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from experiments.pilot.assets import digest
from .build import CACHE, HERE, RESULTS
from .design import read
from .stats import write_csv

REPO=Path(os.environ.get("MERGE_DATA",CACHE.parent))/"vllm"
MERGES={29354:"a4d5d663e295e3b90a515c79df74048bc715e804",
        39016:"257015d5e50029e8ebcbce4fe0c83f43b531552e"}
LAYERS=Path("vllm/model_executor/layers/fused_moe")
API="""#include <torch/extension.h>
void silu_and_mul(torch::Tensor&, torch::Tensor&);
void moe_align_block_size(torch::Tensor, int64_t, int64_t, torch::Tensor,
                          torch::Tensor, torch::Tensor, std::optional<torch::Tensor>);
void moe_sum(torch::Tensor&,torch::Tensor&);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  m.def("moe_align_block_size",&moe_align_block_size);
  m.def("silu_and_mul",&silu_and_mul);
  m.def("moe_sum",&moe_sum);
}
"""


def git(*args):
    return subprocess.check_output(["git","-C",REPO,*args],text=True).strip()


def folder(pr,arm="new"):
    return CACHE/"routing"/f"{pr}_{arm}"


def extract(pr,arm):
    merged=MERGES[pr]
    assert str(pr) in git("log","-1","--format=%s",merged)
    before=git("rev-parse",merged+"^1")
    sha=merged if arm=="new" else before
    root=folder(pr,arm)
    root.mkdir(exist_ok=True,parents=True)
    changes=git("diff","--name-only",before,merged,"--","csrc",str(LAYERS)).splitlines()
    assert changes==[str(LAYERS/"fused_moe.py")],changes
    paths=[str(LAYERS),"benchmarks/kernels/benchmark_moe.py"]
    if arm=="new":
        paths+=["csrc"]
    with subprocess.Popen(["git","-C",REPO,"archive",sha,"--",*paths],stdout=subprocess.PIPE) as child:
        with tarfile.open(fileobj=child.stdout,mode="r|") as arc:
            arc.extractall(root,filter="data")
        assert child.wait()==0
    (root/"sha.txt").write_text(sha)


def build(pr):
    from torch.utils.cpp_extension import load
    for arm in ("old","new"):
        extract(pr,arm)
    root=folder(pr)
    files=[root/"bind.cpp",root/"csrc/activation_kernels.cu",root/"csrc/moe/moe_align_sum_kernels.cu"]
    files[0].write_text(API)
    # PyTorch 2.8 exposes these two c10 types under the original paths.
    if pr==39016:
        compat=root/"compat/torch/headeronly/util"
        compat.mkdir(parents=True,exist_ok=True)
        for name in ("Half","BFloat16"):
            (compat/(name+".h")).write_text(f"#include <c10/util/{name}.h>\n")
    ext=load(f"route_{pr}",[str(f) for f in files],extra_include_paths=[str(root/"csrc"),str(root/"compat")],
             extra_cuda_cflags=["-O3","-DNDEBUG","--expt-relaxed-constexpr","--expt-extended-lambda",
                                "-U__CUDA_NO_HALF_CONVERSIONS__","-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                                "-U__CUDA_NO_HALF_OPERATORS__","-U__CUDA_NO_HALF2_OPERATORS__"],
             build_directory=str(root),verbose=True)
    (root/"so.txt").write_text(ext.__file__)


def binary(pr):
    return Path((folder(pr)/"so.txt").read_text().strip())


def identity(pr):
    return dict(pr=pr,binary=digest(binary(pr)),activation=digest(folder(pr)/"csrc/activation_kernels.cu"),
                align=digest(folder(pr)/"csrc/moe/moe_align_sum_kernels.cu"),
                **{arm+"_sha":(folder(pr,arm)/"sha.txt").read_text().strip() for arm in ("old","new")},
                **{arm+"_digest":digest(folder(pr,arm)/LAYERS/"fused_moe.py") for arm in ("old","new")})


def library(pr):
    from experiments.pilot.common import load_py
    row,=[r for r in read(RESULTS/"moe_builds.csv") if int(r["pr"])==pr]
    assert all(str(v)==row[k] for k,v in identity(pr).items())
    return load_py(f"route_{pr}",binary(pr))


def task(pr):
    filename=CACHE/"build-logs"/f"routing{pr}.log"
    filename.parent.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    with filename.open("w") as f:
        job=subprocess.run([sys.executable,"-m","experiments.merge.moe_build","--one",str(pr)],
                           env=dict(os.environ,MAX_JOBS="3",CUDA_VISIBLE_DEVICES=""),
                           stdout=f,stderr=subprocess.STDOUT)
    row=dict(pr=pr,elapsed_s=time.perf_counter()-start,status=job.returncode)
    if not job.returncode:
        row.update(identity(pr))
    print(pr,job.returncode,flush=True)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--one",type=int,choices=MERGES)
    args=p.parse_args()
    if args.one:
        build(args.one)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=list(pool.map(task,MERGES))
        write_csv(RESULTS/"moe_builds.csv",rows)
        assert all(r["status"]==0 for r in rows)
