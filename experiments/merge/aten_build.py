"""K. Rebuild 16 forward units against one CUDA, PyTorch, ABI and GPU target."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import subprocess

from .aten_extract import SELECT,FILES,compose,fragment,header,name
from .aten_frame import digest,read_files,revisions,TIP
from .build import CACHE,RESULTS
from .stats import write_csv

TARGET=os.environ.get("ATEN_ARCH","80")
FLAGS=("-std=c++17","--expt-relaxed-constexpr","--expt-extended-lambda","-O3","-DNDEBUG",
       "-arch=sm_"+TARGET,"--shared","--cudart=shared","-Xcompiler=-fPIC",
       "-Xlinker=--version-script=export.map","-I.","-I{torch}/include","-o","operator.so",
       "operator.cu","-L{torch}/lib","-lc10","-lc10_cuda","-ltorch_cpu","-ltorch_cuda")
MANIFEST="aten_builds.csv"
EXPORT="{ local: *; };\n"


def binary(pr,side):
    return CACHE/"aten"/str(pr)/side/"operator.so"


def source(pr,side):
    meta=revisions()[pr]
    raw=read_files(pr,meta[side])
    assert {k:digest(t) for k,t in raw.items()}==json.loads(meta[side+"_files"])
    original=raw.pop(FILES[SELECT[pr]]).decode()
    code=compose(pr,side,original)
    headers=dict(header(k,v.decode()) for k,v in raw.items())
    assert len(headers)==len(raw)
    record=dict(pr=pr,side=side,revision=meta[side],original=digest(original),
                retained=digest(fragment(original,pr)),adapted=digest(code),
                headers=json.dumps({k:digest(v) for k,v in headers.items()},sort_keys=True))
    return code,headers,record


def compile_arm(key):
    import torch
    pr,side=key
    text,headers,row=source(pr,side)
    dst=binary(pr,side)
    for filename,content in dict(headers,**{"operator.cu":text,"export.map":EXPORT}).items():
        target=dst.parent/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(content)
    prefix=Path(torch.__file__).resolve().parent
    cmd=["nvcc",*(s.format(torch=prefix) for s in FLAGS)]
    with (dst.parent/"compile.log").open("w") as log:
        subprocess.run(cmd,cwd=dst.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(pr,side,"built",flush=True)
    return dict(**row,arch=TARGET,api=TIP,command=digest("\n".join(FLAGS)),symbol=name(pr,side),
                compiled=digest(dst.read_bytes()))


def main():
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    tasks=[(pr,side) for pr in SELECT for side in ("old","new")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(compile_arm,tasks))
    for pr,side in tasks:
        torch.ops.load_library(binary(pr,side))
        assert hasattr(getattr(torch.ops,name(pr,side)),"run")
    write_csv(RESULTS/MANIFEST,rows)
    print("Ready",len(rows))


if __name__=="__main__":
    main()
