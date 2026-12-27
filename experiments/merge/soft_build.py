"""K3. Change host launch choices only, verify the exact CUDA text sections."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .aten_build import (EXPORT,FLAGS,TARGET,TIP,binary as base,source,MANIFEST as PARENT)
from .aten_extract import name
from .aten_frame import digest
from .build import CACHE,RESULTS
from .design import read
from .stats import write_csv

FIRST=122970
NEXT=144679
PROGRAMS=((FIRST,"old"),(FIRST,"new"),(NEXT,"new"))
MANIFEST="soft_builds.csv"
SECTIONS="soft_sections.csv"


def symbol(p,side):
    return "study_soft_"+str(p)+"_"+side


def binary(p,side):
    return CACHE/"soft"/str(p)/side/"operator.so"


def change(p,side,src):
    assert (p,side) in PROGRAMS
    src=src.replace("TORCH_LIBRARY("+name(p,side)+",","TORCH_LIBRARY("+symbol(p,side)+",")
    before="Tensor host_softmax(const Tensor & input_, const int64_t dim_, const bool half_to_float, const Tensor& output)"
    after=before[:-1]+", int64_t flags)"
    call="(x,-1,false,at::empty_like(x))"
    assert src.count(before)==src.count(call)==1
    src=src.replace(before,after).replace(call,call[:-1]+",g)")
    # Only the first (same input and output dtype) dispatch site is used.
    start=src.index("if (!half_to_float)",src.index(after))
    head=src[:start]
    body=src[start:]
    if p==FIRST:
        if side=="old":
            a="dim3 block = SoftMax_getBlockSize(ILP, dim_size);"
            b="dim3 block = (flags&1) ? dim3(1024) : SoftMax_getBlockSize(ILP, dim_size);"
            assert body.count(a)==2
            body=body.replace(a,b,1)
        else:
            a="dim3 block = SoftMaxForward_getBlockSize(dim_size);"
            b="dim3 block = (flags&1) ? SoftMax_getBlockSize(ILP, dim_size) : SoftMaxForward_getBlockSize(dim_size);"
            assert body.count(a)==2 and body.count("if (can_use_smem)")==2
            body=body.replace(a,b,1).replace("if (can_use_smem)","if (can_use_smem && !(flags&2))",1)
    else:
        a="if (dim_size <= 2048 && dim_size*sizeof(scalar_t) <= 8192)"
        b="if (dim_size <= ((flags&4)?1024:2048) && dim_size*sizeof(scalar_t) <= ((flags&4)?4096:8192))"
        assert body.count(a)==1 and body.count("if(potential_reg_cnt < 10)")==1
        body=body.replace(a,b).replace("if(potential_reg_cnt < 10)","if(potential_reg_cnt < 10 && !(flags&8))")
    return head+body


def sections(path):
    items=[]
    with TemporaryDirectory(dir=path.parent) as tmp:
        subprocess.run(["cuobjdump","-xelf","all",str(path.resolve())],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
        for f in sorted(Path(tmp).glob("*.cubin")):
            raw=f.read_bytes()
            lines=subprocess.check_output(["readelf","-SW",str(f)],stderr=subprocess.DEVNULL,text=True).splitlines()
            matches=[s for s in lines if "] .text." in s]
            for line in matches:
                label,kind,addr,offset,length,*_=line.split("]",1)[1].split()
                assert kind=="PROGBITS" and int(addr,16)==0
                start,size=int(offset,16),int(length,16)
                assert 0<size and start+size<=len(raw)
                # nvcc gives an anonymous namespace a translation-specific prefix.
                tag=re.sub(r"\d+_GLOBAL__N__[0-9a-f]{8}_11_operator_cu_[0-9a-f]{8}_\d+?(?=20softmax_warp_forward|\d\dcunn_)",
                           "_GLOBAL__N__",label)
                items.append((tag,size,digest(raw[start:start+size])))
    assert len(items)>=20 and len({x[0] for x in items})==len(items)
    return sorted(items)


def build_one(key):
    import torch
    p,side=key
    orig,inc,row=source(p,side)
    saved,=[q for q in read(RESULTS/PARENT) if int(q["pr"])==p and q["side"]==side]
    assert all(saved[k]==str(v) for k,v in row.items())
    assert saved["compiled"]==digest(base(p,side).read_bytes())
    program=change(p,side,orig)
    dst=binary(p,side)
    for filename,content in dict(inc,**{"operator.cu":program,"export.map":EXPORT}).items():
        f=dst.parent/filename
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(content)
    prefix=Path(torch.__file__).resolve().parent
    cmd=["nvcc",*(s.format(torch=prefix) for s in FLAGS)]
    with (dst.parent/"compile.log").open("w") as log:
        subprocess.run(cmd,cwd=dst.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    a=sections(base(p,side))
    b=sections(dst)
    assert sorted((i,j) for _,i,j in a)==sorted((i,j) for _,i,j in b),key
    assert a==b,(key,next((x,y) for x,y in zip(a,b) if x!=y))
    print(p,side,len(a),"device sections identical",flush=True)
    lines=[dict(pr=p,side=side,section=x[0],length=x[1],old_hash=x[2],adapted_hash=y[2])
           for x,y in zip(a,b,strict=True)]
    return dict(pr=p,side=side,arch=TARGET,api=TIP,symbol=symbol(p,side),
                before=digest(orig),wrapped=digest(program),command=saved["command"],parent=saved["compiled"],
                compiled=digest(dst.read_bytes()),sections=len(lines),digest=digest(json.dumps(a))),lines


def main():
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    with ThreadPoolExecutor(max_workers=3) as pool:
        products=list(pool.map(build_one,PROGRAMS))
    for p,side in PROGRAMS:
        torch.ops.load_library(binary(p,side))
        assert hasattr(getattr(torch.ops,symbol(p,side)),"run")
    write_csv(RESULTS/MANIFEST,[x for x,v in products])
    write_csv(RESULTS/SECTIONS,[z for x,v in products for z in v])
    print("Ready",len(products))


if __name__=="__main__":
    main()
