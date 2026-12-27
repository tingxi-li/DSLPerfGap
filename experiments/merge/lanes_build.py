"""L. One compiler and runtime, 14 isolated extension libraries."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from .aten_build import EXPORT,FLAGS,TARGET,TIP
from .build import CACHE,RESULTS
from .lanes_extract import FILES,SELECT,compose,exported,fragment,headers
from .lanes_frame import digest,read_files,revisions
from .stats import write_csv

MANIFEST="lanes_builds.csv"


def binary(pr,side):
    return CACHE/"lanes"/str(pr)/side/"operator.so"


def source(pr,side):
    meta=revisions()[pr]
    raw=read_files(pr,meta[side],side)
    assert {k:digest(v) for k,v in raw.items()}==json.loads(meta[side+"_files"])
    original=raw[FILES[SELECT[pr]]].decode()
    code=compose(pr,side,raw)
    inc=headers(pr,raw)
    record=dict(pr=pr,side=side,revision=meta[side],original=digest(original),
                retained=digest(fragment(original,pr)),adapted=digest(code),
                headers=json.dumps({k:digest(v) for k,v in inc.items()},sort_keys=True))
    return code,inc,record


def compile_arm(key):
    import torch
    pr,side=key
    text,inc,row=source(pr,side)
    dst=binary(pr,side)
    for filename,content in dict(inc,**{"operator.cu":text,"export.map":EXPORT}).items():
        target=dst.parent/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(content)
    prefix=Path(torch.__file__).resolve().parent
    cmd=["nvcc",*(s.format(torch=prefix) for s in FLAGS)]
    with (dst.parent/"compile.log").open("w") as log:
        subprocess.run(cmd,cwd=dst.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(pr,side,"built",flush=True)
    return dict(**row,arch=TARGET,api=TIP,command=digest("\n".join(FLAGS)),symbol=exported(pr,side),
                compiled=digest(dst.read_bytes()))


def main():
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    tasks=[(pr,side) for pr in SELECT for side in ("old","new")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(compile_arm,tasks))
    for pr,side in tasks:
        torch.ops.load_library(binary(pr,side))
        assert hasattr(getattr(torch.ops,exported(pr,side)),"run")
    write_csv(RESULTS/MANIFEST,rows)
    print("Ready",len(rows))


if __name__=="__main__":
    main()
