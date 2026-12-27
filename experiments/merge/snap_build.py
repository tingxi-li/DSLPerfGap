"""O/P. Process-local dispatcher and derived thread group sizes, fixed ABI."""
from pathlib import Path
import subprocess

from .aten_build import FLAGS,TARGET,TIP,EXPORT
from .build import CACHE,HERE,RESULTS
from .design import read
from .lanes_build import MANIFEST as LANES,source
from .lanes_frame import digest
from .stats import write_csv

BINARY=CACHE/"snap"/"operator.so"
MANIFEST=RESULTS/"snap_build.csv"
HEADER="9d5dfc907d63dbfeb6ec39497609bf8623e72bfe1084e01b52dba68e6e54f296"
WIDTHS=(1,2,4,8,16)


def make_source():
    checks={v["side"]:v for v in read(RESULTS/LANES) if v["pr"]=="43354"}
    units=[]
    for side,name in (("old","before"),("new","after")):
        c,_,row=source(43354,side)
        assert row["adapted"]==checks[side]["adapted"]
        prefix,c=c.split("__global__ static void compute_cuda_kernel",1)
        c="__global__ static void compute_cuda_kernel"+c.split("static void study_forward",1)[0]
        units.append("namespace %s {\n%s\n}\n"%(name,c))
        if side=="new":
            assert c.count("C10_WARP_SIZE")==5
            for w in WIDTHS:
                units.append("namespace g%d {\n%s\n}\n"%(w,c.replace("C10_WARP_SIZE",str(w))))
    return prefix+"".join(units)+(HERE/"snap_dispatch.cpp").read_text()


def load():
    import torch
    row,=read(MANIFEST)
    assert torch.version.git_version==row["api"]==TIP and row["arch"]==TARGET
    assert row["compiled"]==digest(BINARY.read_bytes())
    assert row["source"]==digest((BINARY.parent/"operator.cu").read_bytes())
    assert digest((Path(torch.__file__).parent/"include/ATen/native/Repeat.h").read_bytes())==HEADER
    torch.ops.load_library(BINARY)
    return row,torch.ops.study_rows


def main():
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    prefix=Path(torch.__file__).resolve().parent
    text=make_source()
    folder=BINARY.parent
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"operator.cu").write_text(text)
    (folder/"export.map").write_text(EXPORT)
    cmd=["nvcc",*(s.format(torch=prefix) for s in FLAGS)]
    with (folder/"compile.log").open("w") as f:
        subprocess.run(cmd,cwd=folder,stdout=f,stderr=subprocess.STDOUT,check=True)
    row=dict(api=TIP,arch=TARGET,source=digest(text),command=digest("\n".join(FLAGS)),
             compiled=digest(BINARY.read_bytes()),header=HEADER)
    write_csv(MANIFEST,[row])
    _,ops=load()
    ops.arm(4,8,7)
    assert ops.disarm()==[0,0,0,0]
    print("Ready",len(WIDTHS))


if __name__=="__main__":
    main()
