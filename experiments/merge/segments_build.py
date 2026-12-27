"""Build the exact reduction, two host controls and a separate empty-segment experiment."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from .bags_build import COMPAT,EXPORT,FLAGS,TIP
from .bags_source import INC,original
from .build import CACHE,RESULTS
from .clean_code import package
from .design import read
from .segments_source import (COMMON,DIFF,ORIGIN,PR,SOURCE,digest,git,verify)
from .stats import write_csv

ARMS=("old","new","one","two","skip")
ROOT=CACHE/"segment-sum"
MANIFEST="segments_builds.csv"
TEXT="segments_sections.csv"
REG='FBGEMM_OP_DISPATCH(CUDA, "segment_sum_csr", fbgemm_gpu::segment_sum_csr_cuda);'
API="""
TORCH_LIBRARY(NAME, m) {
    m.def("run(int batch, Tensor csr_seg, Tensor values) -> Tensor", &fbgemm_gpu::segment_sum_csr_cuda);
}
"""


def name(a):
    return f"merge_csr_{PR}_{a}"


def folder(a):
    return ROOT/name(a)


def compose(code,a):
    assert code.count(REG)==1 and a in ARMS
    body=code.replace(REG,API.replace("NAME",name(a)))
    prefix=COMPAT
    if a in ("one","two"):
        prefix+="static volatile int forced = "+("1" if a=="one" else "2")+";\n"
        key="auto output = blocks_per_segment > 1"
        assert body.count(key)==1
        body=body.replace(key,"if (at::isIntegralType(values.scalar_type(), false)) blocks_per_segment = forced;\n  "+key)
    if a=="skip":
        key="      values_t thread_sum = 0;"
        assert body.count(key)==1
        body=body.replace(key,"""      if (seg_start == seg_end) {
        if (gridDim.y == 1 && threadIdx.x == 0) {
          output_data[seg] = 0;
        }
        continue;
      }
"""+key)
    return prefix+body


def build(a,reuse):
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    row,=[q for q in read(ORIGIN) if q["side"]==("old" if a=="old" else "new")]
    base=folder(a)
    base.mkdir(parents=True,exist_ok=True)
    ref=row["revision"]
    original(ref,base)
    raw=git("show",ref+":"+SOURCE).decode()
    assert digest(raw)==row["sha256"]
    common=git("show",ref+":"+COMMON)
    code=compose(raw,a)
    so=base/"operator.so"
    args=[v.format(torch=Path(torch.__file__).parent) for v in FLAGS]
    if reuse and (base/"audit.json").exists():
        rec,sec=json.loads((base/"audit.json").read_text())
        assert rec["source"]==digest(code) and rec["compiled"]==digest(so.read_bytes())
        assert rec["common"]==digest(common) and rec["flags"]==digest("\n".join(FLAGS))
        return rec,sec
    (base/"operator.cu").write_text(code)
    (base/"common.cuh").write_bytes(common)
    (base/"export.map").write_text(EXPORT)
    print("Building",a,flush=True)
    with (base/"build.log").open("w") as log:
        subprocess.run(["nvcc",*args],stdout=log,stderr=subprocess.STDOUT,cwd=base,check=True)
    deps=(base/"includes.d").read_text().replace(chr(92)," ").split()
    used={Path(t).resolve() if Path(t).is_absolute() else (base/t).resolve() for t in deps if INC in t}
    headers={f.relative_to(base).as_posix():digest(f.read_bytes()) for f in sorted(used)}
    assert DIFF not in headers and len(headers)>10
    torch.ops.load_library(so)
    assert hasattr(getattr(torch.ops,name(a)),"run")
    _,sec=package(base,"operator.so")
    assert sec
    info=dict(pr=PR,arm=a,revision=ref,original=row["sha256"],source=digest(code),compiled=digest(so.read_bytes()),
              api=TIP,section_count=len(sec),name=name(a),headers=json.dumps(headers,sort_keys=True),common=digest(common),
              flags=digest("\n".join(FLAGS)),export=digest(EXPORT),intact=int(a in ("old","new")),
              compiler=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1])
    (base/"audit.json").write_text(json.dumps([info,sec]))
    return info,sec


def check(root=RESULTS,installed=False):
    rows=read(root/MANIFEST)
    keys=read(root/TEXT)
    assert [v["arm"] for v in rows]==list(ARMS)
    for k in ("compiler","headers","common"):
        assert len({v[k] for v in rows})==1
    assert all(k["new"]==k["one"]==k["two"] and k["arch"]=="80" and int(k["size"])>0 for k in keys)
    assert len(keys)==len({(k["cubin"],k["index"]) for k in keys})>0
    for t in rows:
        a=t["arm"]
        ref,=[v for v in read(ORIGIN) if v["side"]==("old" if a=="old" else "new")]
        assert ref["revision"]==t["revision"] and ref["sha256"]==t["original"]
        assert name(a)==t["name"] and t["api"]==TIP and int(t["intact"])==(a in ("new","old"))
        assert t["flags"]==digest("\n".join(FLAGS)) and t["export"]==digest(EXPORT)
        if a in ("new","one","two"):
            assert int(t["section_count"])==len(keys)
        if installed:
            for f,k in (("operator.so","compiled"),("operator.cu","source"),("common.cuh","common")):
                assert digest((folder(a)/f).read_bytes())==t[k]
    return rows,keys


def main(reuse):
    verify()
    import torch
    with ThreadPoolExecutor(max_workers=2) as pool:
        items=list(pool.map(lambda a:build(a,reuse),ARMS))
    manifest=[x for x,_ in items]
    sections={a:v[1] for a,v in zip(ARMS,items,strict=True)}
    assert sections["new"]==sections["one"]==sections["two"]
    controls=[]
    for t in sections["new"]:
        controls.append(dict(cubin=t["cubin"],index=t["index"],arch=t["arch"],symbol=t["symbol"],
                             size=t["size"],new=t["text"],one=t["text"],two=t["text"]))
    write_csv(RESULTS/MANIFEST,manifest)
    write_csv(RESULTS/TEXT,controls)
    check(installed=True)
    print("Checked",len(manifest),"libraries and",len(controls),"device sections")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--reuse",action="store_true")
    main(parser.parse_args().reuse)
