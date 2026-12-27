"""Secondary cumsum diagnostic, keeping the input and all other objects fixed."""
import json
from pathlib import Path
import os
import shlex
import subprocess

from .build import CACHE,RESULTS
from .ggml_build import folder,digest
from .ggml_frame import git,FOLDER
from .stats import write_csv

FIX="5fa66c6e67268a62913200142a19c4e0eae02a26"
SCAN=FOLDER+"/cumsum.cu"
PANELS={"early":(18343,"old",False,True),"late":(18343,"new",False,True),
        "fixed_fallback":(18362,"new",True,True),"fixed":(18362,"new",True,False)}


def target(name):
    return CACHE/"ggml-pinned"/"diagnosis"/name


def build(name):
    pr,side,fix,fallback=PANELS[name]
    d=folder(pr,side)
    commands=json.loads((d/"build/compile_commands.json").read_text())
    flags=shlex.split(next(c for c in commands if c["file"].endswith("/cumsum.cu"))["command"])
    end=flags.index("-c")
    root=target(name)
    root.mkdir(exist_ok=True,parents=True)
    raw=(d/SCAN).read_text()
    if fix:
        assert raw==git("show",FIX+"^1:"+SCAN)
        raw=git("show",FIX+":"+SCAN)
    public=digest(raw.encode())
    if fallback:
        # Disable the optional path only after common.cuh has defined its macros.
        marker="\n#ifdef GGML_CUDA_USE_CUB"
        assert marker in raw
        raw=raw.replace(marker,"\n#undef GGML_CUDA_USE_CUB\n"+marker,1)
    (root/"scan.cu").write_text(raw)
    stream=d/"build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o"
    objects=[stream,d/"call.o",d/"build/ggml/src/libggml-base.a"]
    env={k:v for k,v in os.environ.items() if k not in ("CPATH","CPLUS_INCLUDE_PATH")}
    env["CUDA_VISIBLE_DEVICES"]=""
    with (root/"build.log").open("w") as log:
        for cmd in [flags[:end]+["-I"+str(d/FOLDER),"-c","scan.cu","-o","scan.o"],
                    ["g++","-shared","-o","scan.so",f"-Wl,--version-script={d}/export.map,--gc-sections,-z,defs",
                     "scan.o",*objects,"-lcuda","-lcudart","-lcublas","-lpthread","-ldl"]]:
            subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=log,check=True)
    return dict(arm=name,pr=pr,side=side,fixed=fix,forced=fallback,
                revision=FIX if fix else (d/"revision").read_text(),
                original=public,source=digest(raw.encode()),library=digest((root/"scan.so").read_bytes()))


if __name__=="__main__":
    records=[]
    for name in PANELS:
        print(name,flush=True)
        records.append(build(name))
    write_csv(RESULTS/"ggml_scan_build.csv",records)
