"""Rebind views, epsilon and in-place data pointers on the existing GGML objects."""
import ctypes as ct
import json
import os
import shlex
import subprocess
from time import monotonic

from .build import HERE,RESULTS
from .design import read
from .ggml_build import folder,digest,INCLUDE
from .stats import write_csv
from .suite_evidence import RMS

MANIFEST=RESULTS/"suite_builds.csv"


def manifest():
    prior={x["side"]:x for x in read(RESULTS/"ggml_build.csv") if int(x["pr"])==RMS}
    m={x["side"]:x for x in read(MANIFEST)}
    assert set(prior)==set(m)=={"old","new"}
    for a,d in m.items():
        b=prior[a]
        assert int(d["pr"])==RMS and d["revision"]==b["sha"] and d["op"]==b["source"]
        assert d["flags"]==b["commands"] and d["arch"]==b["arch"] and d["original"]==b["library"]
        assert d["binding"]==digest((HERE/"suite_rms.cu").read_bytes())
        assert all(len(d[k])==64 for k in ("ggml_cuda","norm","internal_ops","wrapper"))
    assert m["old"]["wrapper"]!=m["new"]["wrapper"] and m["old"]["flags"]==m["new"]["flags"]
    return m


def library(side):
    return folder(RMS,side)/"suite.so"


def compile_one(side):
    t=monotonic()
    ref,=[v for v in read(RESULTS/"ggml_build.csv") if int(v["pr"])==RMS and v["side"]==side]
    root=folder(RMS,side)
    assert digest((root/"row.so").read_bytes())==ref["library"]
    assert (root/"revision").read_text()==ref["sha"]
    cmds=json.loads((root/"build/compile_commands.json").read_text())
    unit=("ggml-cuda","norm","internal-ops")
    commands=[]
    for name in unit:
        p,=[v for v in cmds if v["file"].endswith("/"+name+".cu")]
        commands.append(shlex.split(p["command"]))
    objs=[root/"build"/p[p.index("-o")+1] for p in commands]
    flags=commands[0][:commands[0].index("-c")]
    norm=" ".join(shlex.join(args).replace(str(root),"$BUILD").replace(str(INCLUDE),"$CCCL") for args in commands)
    assert digest(norm.encode())==ref["commands"]
    source=HERE/"suite_rms.cu"
    env={k:v for k,v in os.environ.items() if k not in ("CPATH","CPLUS_INCLUDE_PATH")}
    env["CUDA_VISIBLE_DEVICES"]=""
    with (root/"suite-build.log").open("w") as log:
        for call in (flags+["-c",source,"-o","suite.o"],
                     ["g++","-shared","-o",library(side),"-Wl,--version-script=export.map,--gc-sections,-z,defs",
                      "suite.o",*objs,root/"build/ggml/src/libggml-base.a",
                      "-lcuda","-lcudart","-lcublas","-lcublasLt","-lpthread","-ldl"]):
            print(shlex.join([str(x) for x in call]),file=log,flush=True)
            subprocess.run(call,check=True,cwd=root,env=env,stdout=log,stderr=log)
    assert ct.CDLL(str(library(side)),mode=ct.RTLD_LOCAL).merge_ggml_call
    return dict(pr=RMS,side=side,revision=ref["sha"],arch=ref["arch"],flags=ref["commands"],
                original=ref["library"],op=ref["source"],binding=digest(source.read_bytes()),
                **{k.replace("-","_"):digest(obj.read_bytes()) for k,obj in zip(unit,objs,strict=True)},
                wrapper=digest(library(side).read_bytes()),seconds=round(monotonic()-t,3))


if __name__=="__main__":
    write_csv(MANIFEST,[compile_one(a) for a in ("old","new")])
    print("Bound two historical RMS objects")
