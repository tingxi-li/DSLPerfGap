"""Rebuild both Git edges of the historical CUDA TopK launch-limit episode."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from importlib.util import find_spec
import os
from pathlib import Path
import re
import subprocess

from .bounds_source import HISTORY,REVISIONS,source,digest,check
from .build import CACHE,HERE,RESULTS
from .design import read
from .stats import write_csv

ARCH=os.environ.get("ATEN_ARCH","80")
BASE=CACHE/"bounds"/ARCH
MANIFEST="bounds_builds.csv"
FLAGS=("-std=c++17","-O3","-DNDEBUG","-D__CUDA_NO_HALF_OPERATORS__","--expt-relaxed-constexpr","-arch=sm_"+ARCH,
       "-Xcompiler=-fPIC","-Xptxas=-v","--shared","--cudart=shared","-Xlinker=--version-script=export.map",
       "-I{torch}/include","operator.cu","-o","operator.so")
EXPORT="{ global: limits_topk; local: *; };\n"
PRELUDE=r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/util/Half.h>
#include <c10/util/complex.h>
#include <c10/util/BFloat16.h>
#include <c10/macros/Macros.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include <cassert>
#include <algorithm>
#include <utility>
namespace at {
using c10::Half;
using c10::BFloat16;
namespace cuda {
template <typename T>
__host__ __device__ __forceinline__ T ATenCeilDiv(T a,T b){return (a+b-1)/b;}
}}
#include <ATen/cuda/NumericLimits.cuh>
#undef AT_ASSERT
#undef TORCH_CHECK
#define TORCH_CHECK(v,...) do { if(!(v)) throw 53; } while(0)
#define AT_ASSERT(v,...) TORCH_CHECK(v)
#ifndef C10_WARP_SIZE
#define C10_WARP_SIZE 32
#endif
"""


def span(body,first,last):
    start=body.index(first)
    return body[start:body.index(last,start)]


def render(arm):
    s=source(arm)
    def content(name):
        return re.sub(r"(?m)^#(?:include .*|pragma once)\s*$","",s[name])
    k=s["TensorTopK.cu"]
    kernel=span(k,"namespace at {","TORCH_IMPL_FUNC")
    bound=int(re.findall(r"C10_LAUNCH_BOUNDS_1\((\d+)\)",kernel)[0])
    assert bound==(1024 if arm in ("prior","reverted") else 512)
    line,=[l.strip().rstrip("\\").strip() for l in k.splitlines() if "dim3 block(" in l]
    assert str(bound) in line and "ATenCeilDiv" in line
    atom=span(s["THCAtomics.cuh"],"static inline __device__ int32_t gpuAtomicAdd(int32_t", "\n\n")
    if "gpuAtomicAddNoReturn" in s["SortingRadixSelect.cuh"]:
        atom+="\n"+next(l for l in s["THCAtomics.cuh"].splitlines() if "void gpuAtomicAddNoReturn(int32_t" in l)
    collapse=span(s["CPUApplyUtils.h"],"template <typename T>\ninline std::pair<int64_t, int64_t> collapse_dims","\n/*")
    common=span(content("SortingCommon.cuh"),"namespace at {","// For slice sorting")
    sorter=span(content("SortUtils.cuh"),"namespace at {","bool should_use_small_sort")
    sort=s["Sort.cu"]
    assert "HANDLE_CASE(TYPE, A, 2048)" in sort and "bitonicSortKVInPlace<scalar_t, int64_t, A, -1" in sort
    assert all(f"HANDLE_CASE(TYPE, A, {j})" in sort for j in (32,128,1024,2048))
    assert "threshold = 2048" in sort
    host=(HERE/"bounds_host.cuh").read_text()
    host=host.replace("ORIGINAL_BLOCK",line).replace("STRIDE_FIX",str(int("strideTopK" in k)))
    components=[PRELUDE,"namespace at {\n"+collapse+"\n}",content("TensorInfo.cuh"),
                content("THCAsmUtils.cuh"),content("DeviceUtils.cuh"),content("THCDeviceUtils.cuh"),
                content("THCNumerics.cuh"),content("THCTensorMathReduce.cuh"),content("THCScanUtils.cuh"),
                atom,common+"\n}}",content("SortingRadixSelect.cuh"),sorter+"\n}}",
                kernel+"\n}}",host]
    text="\n".join(components)
    return text,dict(arm=arm,revision=REVISIONS[arm],bound=bound,arch=ARCH,
                     kernel_hash=digest(kernel),body_hash=digest(kernel.replace(str(bound),"LIMIT")),
                     host=digest(host),unit=digest(text),flags=json.dumps(FLAGS))


def build(arm):
    text,row=render(arm)
    home=BASE/arm
    home.mkdir(exist_ok=True,parents=True)
    (home/"operator.cu").write_text(text)
    (home/"export.map").write_text(EXPORT)
    torch=Path(find_spec("torch").origin).parent
    cmd=["nvcc",*(v.format(torch=torch) for v in FLAGS)]
    with (home/"build.log").open("w") as f:
        subprocess.run(cmd,cwd=home,stdout=f,stderr=subprocess.STDOUT,check=True)
    return dict(**row,library=digest((home/"operator.so").read_bytes()),
                tool=digest(subprocess.check_output(["nvcc","--version"])))


def resources(arm):
    """Assembler diagnostics and device instructions, never runtime counters."""
    home=BASE/arm
    log=(home/"build.log").read_text()
    asm=subprocess.check_output(["cuobjdump","--dump-sass",home/"operator.so"],text=True)
    blocks={part.split()[0]:part for part in asm.split("Function : ")[1:]}
    for name,stack,stores,loads,regs in re.findall(
        r"Function properties for (\S+)\n\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\nptxas info\s*: Used (\d+) registers",log):
        raw=blocks[name]
        words=re.findall(r"/\*\s*(0x[0-9a-fA-F]{16})\s*\*/",raw)
        assert words and len(words)%2==0
        select="gatherTopK" in name
        assert select or "bitonicSortKVInPlace" in name
        precision=16 if "Half" in name else 32
        if select:
            dimension=int(re.findall(r"jLi([12])ELb1",name)[0])
            width=0
        else:
            dimension=2 if "Li2ELin1" in name else 1
            width=int(re.findall(r"jLi(\d+)EEEv",name)[0])
        yield dict(arm=arm,kernel="selection" if select else "sort",name=name,
                   precision=precision,dimension=dimension,width=width,registers=regs,stack=stack,
                   spill_stores=stores,spill_loads=loads,words=len(words),instructions=digest("".join(words)))


def validate(root=RESULTS,local=False):
    rows=read(root/MANIFEST)
    assert tuple(t["arm"] for t in rows)==HISTORY
    assert {t["bound"] for t in rows}=={"512","1024"}
    assert len({t["body_hash"] for t in rows})==1
    for t in rows:
        assert t["revision"]==REVISIONS[t["arm"]]
        if local:
            assert t["arch"]==ARCH
            home=BASE/t["arm"]
            assert t["library"]==digest((home/"operator.so").read_bytes())
            assert t["unit"]==digest((home/"operator.cu").read_bytes())
    return rows


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--one",choices=HISTORY)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    check()
    if args.one:
        print(build(args.one))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            builds=list(pool.map(build,HISTORY))
        write_csv(RESULTS/MANIFEST,builds)
        machine=[t for a in HISTORY for t in resources(a)]
        assert len(machine)==80
        write_csv(RESULTS/"bounds_machine.csv",machine)
        print(len(validate(local=True)),"launch variants",len(machine),"device entries")
