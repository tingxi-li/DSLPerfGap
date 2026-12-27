"""Compile the Git #6818 Torch binding and its CUDA translation unit on SM80.

Keep the source paths, operator registration, guard, launcher and math. Supply
the small header dependencies needed here in place of the TRT-LLM package.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .build import CACHE, RESULTS
from .clean_code import package
from .host_build import SHA
from .native_build import git
from .stats import write_csv

PREV="2d40e8750bf0d1234646a760bd341ec056f90dd7"
OUT=CACHE/"transport"
NAME="git_default_router"
FILE=NAME+".so"
PYTHON="tensorrt_llm/_torch/modules/fused_moe/routing.py"
OP="cpp/tensorrt_llm/thop/customMoeRoutingOp.cpp"
K="cpp/tensorrt_llm/kernels/"
CU=K+"customMoeRoutingKernels.cu"
ARCH="cpp/include/tensorrt_llm/kernels/archCondition.h"
HEADER="cpp/include/tensorrt_llm/common/cudaUtils.h"
ENV="cpp/tensorrt_llm/common/envUtils.cpp"
SOURCES=(OP, CU, K+"customMoeRoutingKernels.h", K+"moeTopKFuncs.cuh", ARCH, HEADER, ENV, PYTHON)
FLAGS=("-O3","-DNDEBUG","-DENABLE_BF16")
NVCC=("-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
      "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__")


def sha(data):
    return sha256(data).hexdigest()


def source(path,revision=SHA):
    return git("TensorRT-LLM","show",revision+":"+path)


def shim(text):
    start=text.index("inline std::optional<bool> isCudaLaunchBlocking()")
    end=text.index("\n#define PRINT_FUNC_NAME_",start)
    code=text[start:end]
    assert "inline bool doCheckError(" in code and "#define sync_check_cuda_error(" in code
    return """#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

#define TLLM_CHECK_WITH_INFO(condition, message) do{ if (!(condition)) throw std::runtime_error(message); }while(false)
#define check_cuda_error(call) TLLM_CHECK_WITH_INFO((call)==cudaSuccess, #call)
namespace tensorrt_llm::common {
inline void check(cudaError_t status, const char* msg, const char*, int) {
    TLLM_CHECK_WITH_INFO(status == cudaSuccess, msg);
}
""" + code + "\n}\n"


def contents():
    assert git("TensorRT-LLM","rev-parse",SHA+"^1").strip()==PREV
    original={p:source(p) for p in SOURCES}
    assert "if (getSMVersion() >= 90)" in original[ENV] and "bool getEnvEnablePDL()" in original[ENV]
    parts={p:original[p] for p in (OP,CU,K+"customMoeRoutingKernels.h",K+"moeTopKFuncs.cuh",ARCH)}
    parts.update({
        HEADER:shim(original[HEADER]),
        "cpp/include/tensorrt_llm/common/envUtils.h":
            "#pragma once\nnamespace tensorrt_llm::common {inline bool getEnvEnablePDL(){return false;}}\n",
        "cpp/include/tensorrt_llm/common/cudaTypeUtils.cuh":
            "#pragma once\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n",
        "cpp/include/tensorrt_llm/common/opUtils.h":
            "#pragma once\n#include <torch/library.h>\n#include <torch/types.h>\n#include <ATen/cuda/CUDAContext.h>\n",
        "cpp/include/tensorrt_llm/runtime/torchUtils.h":"#pragma once\n",
    })
    inputs={p:sha(x.encode()) for p,x in original.items()}
    inputs[PREV+":"+PYTHON]=sha(source(PYTHON,PREV).encode())
    return parts,inputs


def compile_at(directory):
    from torch.utils.cpp_extension import load
    assert os.environ["TORCH_CUDA_ARCH_LIST"]=="8.0"
    directory.mkdir(parents=True,exist_ok=True)
    parts,_=contents()
    for path,text in parts.items():
        file=directory/path
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text(text)
    load(NAME,[str(directory/p) for p in (OP,CU)],build_directory=str(directory),
         is_python_module=False,verbose=True,extra_cflags=list(FLAGS),
         extra_cuda_cflags=[*FLAGS,*NVCC],
         extra_include_paths=[str(directory/"cpp"),str(directory/"cpp/include")])
    assert (directory/FILE).is_file()


def build():
    parts,inputs=contents()
    def run(path):
        subprocess.run([sys.executable,"-m","experiments.merge.transport_build","--compile",str(path)],
                       check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        for k,x in parts.items():
            assert (path/k).read_bytes()==x.encode()
        return package(path,Path(FILE))
    a,m=run(OUT)
    with TemporaryDirectory() as tmp:
        b,n=run(Path(tmp))
    sections=[dict(original=k,**s) for k,g in ((1,m),(0,n)) for s in g]
    assert m and [(x['size'],x['text']) for x in m]==[(x['size'],x['text']) for x in n]
    binary=[dict(pr=6818,old=PREV,new=SHA,original=k,**r,sections=len(m),
                 inputs=json.dumps(inputs,sort_keys=True),flags=" ".join(FLAGS+NVCC),
                 sources=json.dumps({f:sha(x.encode()) for f,x in parts.items()},sort_keys=True))
            for k,r in ((1,a),(0,b))]
    write_csv(RESULTS/"transport_sections.csv",sections)
    write_csv(RESULTS/"transport_binary.csv",binary)
    print("Repeated SM80 sections",len(m))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--compile",type=Path)
    args=p.parse_args()
    if args.compile is None:
        build()
    else:
        compile_at(args.compile)
