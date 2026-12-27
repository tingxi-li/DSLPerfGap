"""Build original llama.cpp CUDA row ops without compiling unrelated model kernels.

No source changes. CMake supplies the historical compilation definitions for each
translation unit, including the context. The linker drops unused host functions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .build import CACHE, HERE, RESULTS
from .ggml_frame import CASES, SOURCE, FOLDER, revisions, git
from .stats import write_csv
from .append_build import CCCL, INCLUDE

CMAKE = """cmake_minimum_required(VERSION 3.18)
project(merge LANGUAGES C CXX CUDA)
add_subdirectory(ggml)
target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffunction-sections,-fdata-sections>")
target_include_directories(ggml-cuda BEFORE PRIVATE "${ROW_CCCL}/cub" "${ROW_CCCL}/thrust" "${ROW_CCCL}/libcudacxx/include")
"""
OPTIONS = ("BUILD_SHARED_LIBS=OFF GGML_CUDA=ON GGML_CUDA_GRAPHS=OFF GGML_CUDA_FA=OFF "
           "CMAKE_BUILD_TYPE=Release CMAKE_EXPORT_COMPILE_COMMANDS=ON CMAKE_POSITION_INDEPENDENT_CODE=ON "
           "GGML_BUILD_TESTS=OFF GGML_BUILD_EXAMPLES=OFF GGML_NATIVE=OFF GGML_CCACHE=OFF GGML_OPENMP=OFF "
           "GGML_CPU=OFF GGML_CUDA_NCCL=OFF GGML_CUDA_COMPRESSION_MODE=none")
VERSION = "{ global: merge_ggml_call; local: *; };\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def folder(pr, side):
    return CACHE/"ggml-pinned"/f"{pr}-{side}"


def build(pr,side,arch,workers):
    item=revisions()[pr]
    sha=item[side]
    assert git("rev-parse",item["new"]+"^1").strip()==item["old"]
    op,api,dtype,_=CASES[pr]
    root=folder(pr,side)
    root.mkdir(exist_ok=True,parents=True)
    top=root/"build"
    lib=root/"row.so"
    stamp=time.monotonic()
    env={k:v for k,v in os.environ.items() if k not in ("CPATH","CPLUS_INCLUDE_PATH")}
    env["CUDA_VISIBLE_DEVICES"]=""
    assert arch.isdigit()
    marker=root/"revision"
    if marker.exists() and marker.read_text()!=sha:
        raise ValueError("use a fresh build root")
    with (root/"build.log").open("w") as log:
        def run(cmd):
            print(shlex.join([str(x) for x in cmd]),file=log,flush=True)
            subprocess.run(cmd,check=True,cwd=root,env=env,stdout=log,stderr=log)

        if not marker.exists():
            with subprocess.Popen(["git","-C",SOURCE,"archive",sha,"ggml"],stdout=subprocess.PIPE) as ar:
                subprocess.run(["tar","-xC",root],stdin=ar.stdout,check=True)
                assert ar.wait()==0
            marker.write_text(sha)
        (root/"CMakeLists.txt").write_text(CMAKE)
        (root/"export.map").write_text(VERSION)
        run(["cmake","-G","Ninja","-S",".","-B","build","-DCMAKE_CUDA_ARCHITECTURES="+arch+"-real",
             "-DROW_CCCL="+str(INCLUDE),
             *("-D"+k for k in OPTIONS.split())])
        data=json.loads((top/"compile_commands.json").read_text())
        units=["ggml-cuda",op]+(["argsort"] if op=="top-k" else [])
        if pr==33137:
            units.append("internal-ops")
        commands=[shlex.split(next(x["command"] for x in data if x["file"].endswith("/"+f+".cu")))
                  for f in units]
        objects=[args[args.index("-o")+1] for args in commands]
        run(["ninja","-C","build","-j",str(workers),"ggml-base",*objects])
        flags=commands[0][:commands[0].index("-c")]
        extra=[f'-DGGML_OPERATOR_HEADER="ggml-cuda/{op}.cuh"',f"-DGGML_PR={pr}",
               "-DGGML_ORIGINAL_OP="+api,"-DGGML_INPUT_TYPE=GGML_TYPE_"+dtype.upper()]
        run(flags+extra+["-c",HERE/"ggml_call.cu","-o","call.o"])
        run(["g++","-shared","-o",lib,"-Wl,--version-script=export.map,--gc-sections,-z,defs",
             "call.o",*(top/p for p in objects),top/"ggml/src/libggml-base.a",
             "-lcuda","-lcudart","-lcublas",*(["-lcublasLt"] if pr==33137 else []),"-lpthread","-ldl"])
        run([sys.executable,"-c","import ctypes as c;assert c.CDLL('./row.so').merge_ggml_call"])
    src=root/FOLDER/(op+".cu")
    assert subprocess.check_output(["git","-C",SOURCE,"show",f"{sha}:{FOLDER}/{op}.cu"])==src.read_bytes()
    norm=" ".join(shlex.join(args).replace(str(root),"$BUILD").replace(str(INCLUDE),"$CCCL") for args in commands)
    return dict(pr=pr,side=side,sha=sha,arch=arch,source=digest(src.read_bytes()),commands=digest(norm.encode()),
                operation=op,cccl=CCCL,library=digest(lib.read_bytes()),size=lib.stat().st_size,
                elapsed_s=round(time.monotonic()-stamp,3))


def main(a):
    # append_build is the earlier stage that prepares this header revision.
    assert subprocess.check_output(["git","-C",INCLUDE,"rev-parse","HEAD"],text=True).strip()==CCCL
    results=[]
    errors=[]
    for pr in a.pr:
        for side in a.side:
            target=folder(pr,side)
            print("Build",pr,side,flush=True)
            try:
                meta=build(pr,side,a.arch,a.workers)
                (target/"meta.json").write_text(json.dumps(meta)+"\n")
                print(meta["elapsed_s"],meta["size"],flush=True)
            except (OSError,subprocess.CalledProcessError,ValueError,StopIteration) as exc:
                errors.append((pr,side))
                print("Error",pr,side,exc,flush=True)
                if (target/"build.log").exists():
                    print((target/"build.log").read_text()[-1100:],flush=True)
    if errors:
        raise RuntimeError(errors)
    for pr,r in revisions().items():
        for side in ("old","new"):
            target=folder(pr,side)
            if not (target/"meta.json").exists():
                return
            row=json.loads((target/"meta.json").read_text())
            assert row["sha"]==r[side] and row["arch"]==a.arch
            assert row["library"]==digest((target/"row.so").read_bytes())
            results.append(row)
    write_csv(RESULTS/"ggml_build.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pr",type=int,nargs="+",choices=tuple(CASES),default=list(CASES))
    p.add_argument("--side",nargs="+",choices=("old","new"),default=["old","new"])
    p.add_argument("--arch",default=os.getenv("GGML_ARCH","80"))
    p.add_argument("--workers",type=int,default=int(os.getenv("MAX_JOBS","4")))
    main(p.parse_args())
