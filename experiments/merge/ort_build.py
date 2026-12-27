"""Compile the changed production CUDA fragments with a compact C binding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .build import CACHE, HERE, RESULTS
from .ort_frame import FOLDER,TENSOR,OPS,git,revisions,changed
from . import ort_bind
from .stats import write_csv

DIR=CACHE/"ort"
MANIFEST="ort_builds.csv"
TARGET=os.environ.get("ORT_ARCH","80")
assert re.fullmatch(r"(80|89|90)",TARGET)
FLAGS=("-std=c++17","--expt-relaxed-constexpr","-O3","-DNDEBUG","--compiler-options=-fPIC",
       "-arch=sm_"+TARGET,"--shared","--cudart=shared","-Xlinker=--version-script=export.map",
       "-o","operator.so","operator.cu")
EXPORT="{ global: ort_setup; ort_launch; ort_destroy; local: *; };\n"


def digest(s):
    return sha256(s.encode() if isinstance(s,str) else s).hexdigest()


def library(pr,side):
    return DIR/f"{pr}-{side}"/"operator.so"


def without_imports(src):
    return re.sub(r"^#\s*(?:include|pragma once)\b.*$","",src,flags=re.M)


def namespace(src):
    return "namespace onnxruntime { namespace cuda {\n"+src+"\n} }\n"


def headers(get):
    div=without_imports(get(FOLDER+"/shared_inc/fast_divmod.h"))
    util=without_imports(get(FOLDER+"/shared_inc/cuda_utils.h"))
    if "struct TArray" in util:
        stop=util.index("\n};",util.index("struct TArray"))+3
        util=util[:stop]+"\n} }\n"
        arrays=1
    else:
        util=""
        arrays=0
    common=get(FOLDER+"/cu_inc/common.cuh")
    begin=common.index("#ifndef CUDA_LONG")
    end=common.index("return;",common.index("#define CALCULATE_ELEMENTWISE_INDEX_OR_EXIT"))+7
    declarations=namespace(common[begin:end])
    return div+util+declarations+f"#define ORT_ARRAYS {arrays}\n"


def translation(pr,op,side,src,get):
    if op in ("resize","expand","scatter_elements"):
        src=src.replace("cudaMemcpyDeviceToDevice, 0)", "cudaMemcpyDeviceToDevice, active_stream)").replace("cudaMemcpyDeviceToDevice)", "cudaMemcpyDeviceToDevice, active_stream)")
    if op=="upsample":
        src="namespace onnxruntime { enum UpsampleMode {NN, LINEAR}; }\n"+src
    if op in ("onehot","where","upsample","pad","resize","scatter_elements"):
        src=src[:src.index("#define SPECIALIZED_")]+"\n} }\n"
    if pr==11374 and side=="new":
        src=src[:src.index("template <typename T, typename TIndex, typename TFunc>\nStatus ScatterElementsImplInternal")]+"\n} }\n"
    if op=="slice":
        if src.index("Status SliceImpl(")<src.index("Status SliceImplEx("):
            # Ignore unused outer wrappers, preserving the templated forward launcher.
            end=src.index("#define HANDLE_DIMS") if "#define HANDLE_DIMS" in src else src.index("template <bool is_grad>\nStatus SliceImplEx")
            src=src[:src.index("Status SliceImpl(")]+src[end:]
        else:
            src=src[:src.index("Status SliceImpl(")]+"\n} }\n"
    return without_imports(src)


def stream_launch(src):
    # Pre-stream versions use the legacy default stream. Adapt the host
    # launch only. Stream and semantics are matched across revisions.
    patches=[]
    def call(m):
        args=m[1]
        if args.count(",")==1:
            patches.append(args)
            return "<<<"+args+", 0, active_stream>>>"
        if args.rstrip().endswith((", 0",",0")) and args.count(",")==2:
            patches.append(args)
            return "<<<"+args+", active_stream>>>"
        return m[0]
    return re.sub(r"<<<([^;<>]+?)>>>",call,src),len(patches)


def compose(pr,op,side,get):
    src=get(changed(pr))
    pre=headers(get)
    if pr in (2624,2626,2628):
        pre+=(HERE/"ort_buffers.cuh").read_text()
    op_part=translation(pr,op,side,src,get)
    # Retain the hash of the calling site as well as the CUDA source.
    get(TENSOR+"/"+("upsample" if op=="resize" else op)+".cc")
    wrapper=ort_bind.code(pr,op,side,src,get)
    op_part,count=stream_launch(op_part)
    assert not any(("<<<" in x or "cudaMemcpyAsync(" in x) and "stream" not in x
                   for x in op_part.splitlines() if not x.lstrip().startswith("//"))
    code="\n".join([(HERE/"ort_common.cuh").read_text(),pre,op_part,(HERE/"ort_entry.cuh").read_text(),wrapper])
    return code,dict(headers=digest(pre),unit=digest(op_part),binding=digest(wrapper),stream_edits=count)


def build(job):
    pr,side,item,compile,keep=job
    op=OPS[pr]
    reads={}
    def get(path):
        s=git("show",item[side]+":"+path)
        reads[path]=digest(s)
        return s.decode()
    code,record=compose(pr,op,side,get)
    assert reads[changed(pr)]==item[side+"_sha256"]
    target=library(pr,side)
    where=target.parent
    where.mkdir(parents=True,exist_ok=True)
    cu=where/"operator.cu"
    tag=digest("\n".join(FLAGS)+EXPORT+code)
    (where/"export.map").write_text(EXPORT)
    cu.write_text(code)
    current=where/"fingerprint.txt"
    if not compile:
        return {}
    if not (keep and current.is_file() and target.is_file() and current.read_text()==tag):
        if current.exists():
            current.unlink()
        with (where/"compile.log").open("w") as f:
            status=subprocess.run(["nvcc",*FLAGS],cwd=where,stdout=f,stderr=subprocess.STDOUT)
        if status.returncode:
            print("FAIL",pr,side,where/"compile.log",flush=True)
            return {}
        current.write_text(tag)
    for name in ("ort_setup","ort_launch","ort_destroy"):
        assert " "+name+"\n" in subprocess.check_output(["nm","-D","--defined-only",target],text=True)
    return dict(pr=pr,op=op,side=side,revision=item[side],arch=TARGET,sha256=reads[changed(pr)],
                source=digest(code),**record,command=digest("\n".join(FLAGS)),compiled=digest(target.read_bytes()),
                inputs=json.dumps(reads,sort_keys=True))


def main(opts):
    items=revisions()
    ids=opts.pr or list(OPS)
    todo=[(p,a,items[p],not opts.emit,opts.reuse) for p in ids for a in ("old","new")]
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        rows=list(pool.map(build,todo))
    ok=sum(bool(x) for x in rows)
    print("Compiled",ok,"of",len(todo))
    if not opts.emit:
        assert ok==len(todo)
        if not opts.pr:
            write_csv(RESULTS/MANIFEST,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pr",nargs="+",type=int,choices=OPS)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--emit",action="store_true")
    p.add_argument("--reuse",action="store_true")
    main(p.parse_args())
