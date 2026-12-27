"""Bind the rank predicate in the landed Paddle TopK fix. No change to the study sample."""
from dataclasses import replace
import json
from unittest.mock import patch

from . import framework_build as fw,framework_paddle as pd
from .build import RESULTS
from .design import read
from .framework_frame import git
from .stats import write_csv

FIX=41296
REV="3b686b189e81f57455abb6737b581d306987bbae"
PARENT="16bfcd18ada44866104b265f9970aeaaed389b34"
FILE="paddle/phi/kernels/gpu/top_k_kernel.cu"
TEST="    if (input_width >= 1024 && in_dims.size() == 1) {"
BEFORE=TEST.replace("in_dims.size()","input_height")
DOC="pd_rank_builds.csv"


def build_fix(pr,side,source):
    assert (pr,side,source.revision)==(FIX,"new",REV)
    original=source(FILE)
    assert fw.edit(original,TEST,BEFORE)==git("pd","show",PARENT+":"+FILE).decode()
    assert git("pd","show","-s","--format=%P",REV).decode().strip()==PARENT
    assert git("pd","diff","--name-only",PARENT,REV).decode().splitlines()==[FILE]
    # The previous translator searches for the old predicate as an
    # extraction delimiter. Restore the new line verbatim after extraction.
    def renamed(key):
        return fw.edit(original,TEST,BEFORE) if key==FILE else source(key)
    u=pd.matrix_topk(40941,side,renamed)
    call=fw.edit(u.launch,BEFORE,TEST)
    assert call.count(TEST)==1 and BEFORE not in call
    call="""
fw_require(q.m==1 && q.flags>=1 && q.flags<=3 && q.mode==1 && q.n>0);
phi::DDim in_dims(q.flags,1);
in_dims.back()=q.n;
"""+call
    assert original[original.index(TEST):original.index("      // 2. Sort if needed",original.index(TEST))] in call
    defs=u.definitions.replace("#define PADDLE_WITH_CUDA 1", """#define PADDLE_WITH_CUDA 1
#define CUDA_ARCH_FP16_SUPPORTED(value) ((value)>=530)""")
    assert "#define CUDA_ARCH_FP16_SUPPORTED" in defs and u.types==("float",)
    return replace(u,definitions=defs,launch=call)


def build():
    with patch.object(pd,"generate",build_fix):
        x=fw.build(FIX,"new",{FIX:dict(project="pd",new=REV,op="topk")})
    write_csv(RESULTS/DOC,[x])
    return x


def manifest(root=RESULTS,on_device=False):
    entry,=read(root/DOC)
    base,=[x for x in read(root/"framework_builds.csv") if x["pr"]=="40941" and x["side"]=="new"]
    for k in ("arch","compiler","exports","flags","host","links","nvcc","op","types"):
        assert entry[k]==base[k]
    assert (entry["pr"],entry["side"],entry["revision"])==(str(FIX),"new",REV)
    paths=json.loads(entry["files"])
    assert set(paths)==set(json.loads(base["files"])) and FILE in paths
    assert all(len(v)==64 for v in paths.values())
    if on_device:
        folder=fw.DIRECTORY/f"{FIX}-new"
        for field,target in (("library","operator.so"),("source","operator.cu"),("exports","export.map")):
            assert fw.digest((folder/target).read_bytes())==entry[field]
        assert {k:str(v) for k,v in json.loads((folder/"manifest.json").read_text()).items()}==entry
    return entry


if __name__=="__main__":
    build()
    print(manifest(on_device=True)["source"])
