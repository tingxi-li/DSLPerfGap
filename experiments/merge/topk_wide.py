"""A one-column override on the merged launcher, using the full backend objects."""
import ctypes as ct
import json
import os
import shlex
import subprocess
from time import monotonic

from .build import RESULTS
from .design import read
from .topk_build import (ARMS as BASE_ARMS, MANIFEST as BASE_MANIFEST, FOLDER,
                         folder, wrapper as ordinary, digest, check_tree)
from .stats import write_csv

WIDTH_THRESHOLD="GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT"
ARMS={**BASE_ARMS,"wide":("new",4097)}
MANIFEST="topk_wide.csv"


def wrapper(arm):
    return folder("new")/"wide.so" if arm=="wide" else ordinary(arm)


def main():
    check_tree()
    start=monotonic()
    meta=read(RESULTS/BASE_MANIFEST)
    assert len(meta)==4
    ref,=[x for x in meta if x["arm"]=="new"]
    assert ref["wrapper"]==digest(ordinary("new").read_bytes())
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("CPATH","CPLUS_INCLUDE_PATH"):
        os.environ.pop(key,None)
    base=folder("new")
    cmds=json.loads((base/"build/compile_commands.json").read_text())
    def args(f):
        item,=[x for x in cmds if x["file"]==str(base/"src"/FOLDER/(f+".cu"))]
        return shlex.split(item["command"])
    def obj(f):
        a=args(f)
        return base/"build"/a[a.index("-o")+1]
    call=args("top-k")
    path=base/"wide.o"
    call[call.index("-o")+1]=str(path)
    call.insert(1,"-D"+WIDTH_THRESHOLD+"=4097")
    lib=wrapper("wide")
    subprocess.run(call,check=True,cwd=base)
    subprocess.run(["g++","-shared","-o",lib,"-Wl,--version-script=export.map,--gc-sections,-z,defs",
                    "call.o",obj("ggml-cuda"),path,obj("argsort"),"build/ggml/src/libggml-base.a",
                    "-lcuda","-lcudart","-lcublas","-lcublasLt","-lpthread","-ldl"],check=True,cwd=base)
    assert ct.CDLL(str(lib),mode=ct.RTLD_LOCAL).merge_ggml_call
    row=dict(ref,arm="wide",threshold=4097,knob=WIDTH_THRESHOLD,wrapper=digest(lib.read_bytes()),
             seconds=round(monotonic()-start,3))
    assert row["wrapper"]!=ref["wrapper"]
    write_csv(RESULTS/MANIFEST,[*meta,row])


if __name__=="__main__":
    main()
