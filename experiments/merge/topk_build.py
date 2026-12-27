"""Build the project's own CUDA backend-ops runner and graph-enabled TOP_K launchers."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import monotonic

from .build import CACHE,HERE,RESULTS
from .ggml_build import digest,CCCL,INCLUDE,SOURCE,FOLDER,VERSION
from .ggml_frame import git,revisions
from .stats import write_csv

PR=28713
BASE=revisions()[PR]
TEST="tests/test-backend-ops.cpp"
CONTEXT=("ggml-cuda.cu","top-k.cu","argsort.cu","argsort.cuh")
ROOT=CACHE/"llama-graphs"
FLAGS=("BUILD_SHARED_LIBS=OFF LLAMA_BUILD_TESTS=ON LLAMA_BUILD_EXAMPLES=OFF LLAMA_BUILD_TOOLS=OFF "
       "LLAMA_BUILD_SERVER=OFF LLAMA_BUILD_APP=OFF LLAMA_BUILD_UI=OFF LLAMA_OPENSSL=OFF LLAMA_BUILD_MTMD=OFF "
       "GGML_CUDA=ON GGML_CUDA_FA=OFF GGML_NATIVE=OFF GGML_CCACHE=OFF GGML_OPENMP=OFF GGML_CUDA_NCCL=OFF "
       "GGML_CUDA_COMPRESSION_MODE=none CMAKE_BUILD_TYPE=Release CMAKE_EXPORT_COMPILE_COMMANDS=ON "
       "CMAKE_POSITION_INDEPENDENT_CODE=ON")
THRESHOLD="GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC"
ARMS={"old":("old",None),"new":("new",None),"restore":("new",1024),"sort":("new",2147483647)}
ROW_THRESHOLD="GGML_CUDA_TOP_K_NROWS_THRESHOLD"
MANIFEST="topk_builds.csv"


def original(arm,file):
    return subprocess.check_output(["git","-C",SOURCE,"show",BASE[arm]+":"+str(file)])


def folder(arm):
    return ROOT/arm


def binary(arm,cap=False):
    return folder(arm)/"build/bin"/("test-1024" if cap else "test-backend-ops")


def wrapper(arm):
    return folder(ARMS[arm][0])/(arm+".so")


def check_tree():
    assert git("rev-parse",BASE["new"]+"^1").strip()==BASE["old"]
    changed=set(git("diff","--name-only",BASE["old"],BASE["new"]).splitlines())
    assert changed=={TEST,*(str(Path(FOLDER)/f) for f in CONTEXT)}
    assert subprocess.check_output(["git","-C",INCLUDE,"rev-parse","HEAD"],text=True).strip()==CCCL
    assert not subprocess.check_output(["git","-C",INCLUDE,"diff","HEAD","--","cub","thrust","libcudacxx/include"])


def capped(test):
    before=b"static const size_t graph_nodes = 8192;"
    assert test.count(before)==2
    # The first occurrence is the perf evaluator. No edit to correctness mode.
    return test.replace(before,b"static const size_t graph_nodes = 1024;",1)


def build(side,arch,workers):
    sha=BASE[side]
    local=folder(side)
    local.mkdir(exist_ok=True,parents=True)
    env={k:v for k,v in os.environ.items() if k not in ("CPATH","CPLUS_INCLUDE_PATH")}
    env["CUDA_VISIBLE_DEVICES"]=""
    marker=local/"revision"
    src=local/"src"
    top=local/"build"
    test=src/TEST
    start=monotonic()
    if not marker.exists():
        src.mkdir(exist_ok=True)
        with subprocess.Popen(["git","-C",SOURCE,"archive",sha],stdout=subprocess.PIPE) as ar:
            subprocess.run(["tar","-xC",src],stdin=ar.stdout,check=True)
            assert ar.wait()==0
        marker.write_text(sha)
    assert marker.read_text()==sha and arch.isdigit()
    for file in CONTEXT:
        path=Path(FOLDER)/file
        assert (src/path).read_bytes()==original(side,path)
    assert test.read_bytes() in (original(side,TEST),original("new",TEST))
    if test.read_bytes()!=original("new",TEST):
        test.write_bytes(original("new",TEST))
    stream=local/"build.log"
    with stream.open("a") as log:
        def run(*cmd):
            print(shlex.join([str(x) for x in cmd]),file=log,flush=True)
            subprocess.run(cmd,check=True,cwd=local,env=env,stdout=log,stderr=log)
        includes=" ".join("-I"+str(INCLUDE/p) for p in ("cub","thrust","libcudacxx/include"))
        run("cmake","-G","Ninja","-S","src","-B","build",*("-D"+k for k in FLAGS.split()),
            "-DCMAKE_CUDA_ARCHITECTURES="+arch+"-real",
            "-DCMAKE_CUDA_FLAGS="+includes+" -Xcompiler=-ffunction-sections,-fdata-sections")
        assert "GGML_CUDA_GRAPHS:BOOL=ON" in (top/"CMakeCache.txt").read_text()
        commands=json.loads((top/"compile_commands.json").read_text())
        def unit(filename):
            row,=[x for x in commands if Path(x["file"])==src/filename]
            return shlex.split(row["command"])
        calls=[unit(str(Path(FOLDER)/f)) for f in CONTEXT[:3]]
        tc=unit(TEST)
        assert all("-DGGML_CUDA_USE_GRAPHS" in c and "-I"+str(INCLUDE/"cub") in c for c in calls)
        run("ninja","-C","build","-j",str(workers),"test-backend-ops")
        # Keep the shipped runner in place. Build the cap sensitivity from its own commands.
        out_idx=tc.index("-o")+1
        baseobj=tc[out_idx]
        limit=src/"tests/test-backend-ops-1024.cpp"
        limit.write_bytes(capped(test.read_bytes()))
        relative=Path("build")/"bin/test-backend-ops"
        assert (local/relative).is_file()
        links=subprocess.check_output(["ninja","-C",top,"-t","commands","test-backend-ops"],text=True).splitlines()
        line,=[s for s in links if " -o bin/test-backend-ops " in s]
        assert line.count(baseobj)==1
        cmd=[str(limit) if v==str(test) else "capped.o" if v==baseobj else v for v in tc]
        assert str(limit) in cmd and cmd.count("capped.o")==1
        run("cmake","-E","chdir","build",*cmd)
        link=line.replace(baseobj,"capped.o").replace(" -o bin/test-backend-ops "," -o bin/test-1024 ")
        run("cmake","-E","chdir","build","bash","-ec",link)
        assert binary(side,True).is_file()
        # Bind the entry point directly to the same compiled launcher objects.
        (local/"export.map").write_text(VERSION)
        objects=[top/c[c.index("-o")+1] for c in calls]
        args=calls[0][:calls[0].index("-c")]
        run(*args,'-DGGML_OPERATOR_HEADER="ggml-cuda/top-k.cuh"',"-DGGML_PR=28713",
            "-DGGML_ORIGINAL_OP=ggml_cuda_op_top_k","-DGGML_INPUT_TYPE=GGML_TYPE_F32",
            "-c",HERE/"ggml_call.cu","-o","call.o")
        fmt=lambda cmd:shlex.join(cmd).replace(str(local),"$BUILD").replace(str(INCLUDE),"$CCCL")
        base=top/"ggml/src/libggml-base.a"
        assert base.is_file()
        records=[]
        for arm,(key,threshold) in ARMS.items():
            if key!=side:
                continue
            lib=wrapper(arm)
            obj=list(objects)
            if threshold:
                call=calls[1].copy()
                call[call.index("-o")+1]=str(local/(arm+".o"))
                knob=ROW_THRESHOLD if arm=="sort" else THRESHOLD
                run(*call[:1],"-D"+knob+"="+str(threshold),*call[1:])
                obj[1]=local/(arm+".o")
            run("g++","-shared","-o",lib,"-Wl,--version-script=export.map,--gc-sections,-z,defs",
                "call.o",*obj,base,"-lcuda","-lcudart","-lcublas","-lcublasLt","-lpthread","-ldl")
            run(sys.executable,"-c","import ctypes as c;assert c.CDLL('./"+lib.name+"').merge_ggml_call")
            records.append(dict(arm=arm,backend=side,revision=sha,arch=arch,cccl=CCCL,
                     commands=digest(" ".join(map(fmt,calls+[tc])).encode()),graphs=1,
                     threshold=threshold,knob=knob if threshold else None,source=digest(original(side,Path(FOLDER)/"top-k.cu")),
                     test=digest(test.read_bytes()),limited=digest(limit.read_bytes()),
                     wrapper=digest(lib.read_bytes()),stock=digest(binary(side).read_bytes()),
                     cap=digest(binary(side,True).read_bytes()),seconds=round(monotonic()-start,3)))
    return records


def main(args):
    check_tree()
    rows=[]
    for side in ("old","new"):
        print("Build full backend",side,flush=True)
        records=build(side,args.arch,args.workers)
        print("Complete",side,records[-1]["seconds"],flush=True)
        rows+=records
    assert {x["arm"] for x in rows}==set(ARMS)
    for key in ("arch","cccl","commands","graphs","test","limited"):
        assert len({x[key] for x in rows})==1
    write_csv(RESULTS/MANIFEST,rows)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--arch",default=os.getenv("GGML_ARCH","80"))
    p.add_argument("--workers",default=int(os.getenv("MAX_JOBS","4")),type=int)
    main(p.parse_args())
