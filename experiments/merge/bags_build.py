"""FBGEMM V2 entry points. No CUDA calls. Compare device .text for host controls."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import subprocess

from .aten_build import FLAGS as COMMON,EXPORT,TIP
from .bags_source import PRS,INC,SOURCES,digest,original,verify
from .build import CACHE,RESULTS
from .clean_code import package
from .design import read
from .stats import write_csv

ARMS=("old","new","off","thread")
STAGING=CACHE/"fb-bags"
BUILD="bags_builds.csv"
DEVICE="bags_sections.csv"
FLAGS=("-I"+INC,"-MD","-MF","includes.d",*(v.replace("c++17","c++20") for v in COMMON))
# PyTorch 2.8 lacks a string helper used only when reporting a launch failure.
COMPAT="""#include <cuda_runtime.h>
namespace c10::cuda {
inline const char* get_cuda_error_help(cudaError_t) {return "";}
}
"""
SWITCH="""
namespace fbgemm_gpu::config {
bool is_feature_enabled(const FeatureGateName& flag) {
  TORCH_CHECK(flag == FeatureGateName::BOUNDS_CHECK_THREAD_PER_BAG);
  return STATE;
}
}
"""
API="""
#include <torch/library.h>
static void invoke(at::Tensor rows, at::Tensor idx, at::Tensor offs, at::Tensor warning, int64_t mode) {
  const int64_t T=rows.size(0), total=offs.size(0)-1;
  TORCH_CHECK(T>0 && total>0 && total%T==0 && mode==EXPECTED);
  _bounds_check_indices_cuda_v2(rows, idx, offs, static_cast<BoundsCheckMode>(mode), warning, std::nullopt,
    std::nullopt, 0, std::nullopt, 0, 0, T, total/T, total, false, false, false);
}
TORCH_LIBRARY(NAMESPACE, m) {
  m.def("run(Tensor rows, Tensor(a!) idx, Tensor(b!) offs, Tensor(c!) warnings, int mode) -> ()", &invoke);
}
"""


def symbol(p,arm):
    return f"merge_bags_{p}_{arm}"


def folder(p,arm):
    return STAGING/symbol(p,arm)


def compose(raw,p,arm):
    assert arm in ARMS and p in PRS
    mode=1 if p==6835 else 7
    option="" if p==6835 and arm=="old" else SWITCH.replace("STATE","false" if arm=="off" else "true")
    control=arm=="thread"
    if control:
        condition="if (use_thread_per_bag_kernel) {"
        assert raw.count(condition)==1
        raw=raw.replace(condition,"if (use_thread_per_bag_kernel || force_thread) {")
    prefix=COMPAT+("static volatile bool force_thread = true;" if control else "")
    return prefix+raw+option+API.replace("EXPECTED",str(mode)).replace("NAMESPACE",symbol(p,arm))


def compile_one(p,arm):
    import torch
    assert torch.version.git_version==TIP and torch._C._GLIBCXX_USE_CXX11_ABI
    source,=[x for x in read(SOURCES) if int(x["pr"])==p and x["side"]==("old" if arm=="old" else "new")]
    root=folder(p,arm)
    root.mkdir(parents=True,exist_ok=True)
    raw=original(source["revision"],root)
    assert digest(raw)==source["sha256"]
    code=compose(raw,p,arm)
    (root/"operator.cu").write_text(code)
    (root/"export.map").write_text(EXPORT)
    flags=[x.format(torch=Path(torch.__file__).parent) for x in FLAGS]
    print("Compiling",p,arm,flush=True)
    with (root/"build.log").open("w") as log:
        subprocess.run(["nvcc",*flags],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    deps=(root/"includes.d").read_text().replace(chr(92)," ").split()
    used={Path(t).resolve() if Path(t).is_absolute() else (root/t).resolve() for t in deps if "fbgemm_gpu/include" in t}
    headers={v.relative_to(root).as_posix():digest(v.read_bytes()) for v in sorted(used)}
    assert len(headers)>10 and all("embedding_forward_template_helpers.cuh" not in t for t in headers)
    assert all(key.startswith(INC+"/") for key in headers)
    so=root/"operator.so"
    torch.ops.load_library(so)
    assert hasattr(getattr(torch.ops,symbol(p,arm)),"run")
    _,sections=package(root,"operator.so")
    assert sections
    info=dict(pr=p,arm=arm,revision=source["revision"],original=source["sha256"],header_tree=source["headers"],
              header_count=len(headers),headers=json.dumps(headers,sort_keys=True),bound=digest(code),
              intact=int(arm!="thread"),compiled=digest(so.read_bytes()),symbol=symbol(p,arm),api=TIP,
              compiler=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1],
              flags=digest("\n".join(FLAGS)),export=digest(EXPORT),sections=len(sections))
    (root/"audit.json").write_text(json.dumps([info,sections]))
    return info,sections


def check(root=RESULTS,installed=False):
    rows=read(root/BUILD)
    sections=read(root/DEVICE)
    sources=read(SOURCES)
    assert len(rows)==8 and len(sources)==6
    assert len({t["compiler"] for t in rows})==1 and len({t["flags"] for t in rows})==1
    for p in PRS:
        src={k["side"]:k for k in sources if int(k["pr"])==p}
        assert src["new"]["source"]==src["pr"]["source"] and src["old"]["source"]!=src["new"]["source"]
        assert src["new"]["sha256"]==src["pr"]["sha256"] and src["pr"]["host"]==src["new"]["host"]
        group={t["arm"]:t for t in rows if int(t["pr"])==p}
        assert set(group)==set(ARMS)
        for arm,v in group.items():
            original=src["old" if arm=="old" else "new"]
            assert v["revision"]==original["revision"] and v["original"]==original["sha256"]
            assert v["header_tree"]==original["headers"] and v["api"]==TIP
            assert v["symbol"]==symbol(p,arm) and int(v["intact"])==(arm!="thread")
            assert v["flags"]==digest("\n".join(FLAGS)) and v["export"]==digest(EXPORT)
            assert v["headers"]==group[arm if arm=="old" else "new"]["headers"]
            assert len(json.loads(v["headers"]))==int(v["header_count"])>10
            if installed:
                for name,key in (("operator.cu","bound"),("operator.so","compiled"),("export.map","export")):
                    assert digest((folder(p,arm)/name).read_bytes())==v[key]
        part=[x for x in sections if int(x["pr"])==p]
        assert len(part)==int(group["new"]["sections"])==int(group["off"]["sections"])==int(group["thread"]["sections"])
        assert len({(x["cubin"],x["index"]) for x in part})==len(part)
        assert all(x["new"]==x["off"]==x["thread"] and x["arch"]=="80" and int(x["size"])>0 for x in part)
    return rows,sections


def build(reuse=False):
    verify()
    rows,parts=[],[]
    for p in PRS:
        kernels={}
        for arm in ARMS:
            file=folder(p,arm)/"audit.json"
            if reuse and file.exists():
                info,kernels[arm]=json.loads(file.read_text())
                raw=original(info["revision"],folder(p,arm))
                assert digest(compose(raw,p,arm))==info["bound"] and digest((file.parent/"operator.so").read_bytes())==info["compiled"]
                assert digest("\n".join(FLAGS))==info["flags"]
            else:
                info,kernels[arm]=compile_one(p,arm)
            rows.append(info)
        assert kernels["new"]==kernels["off"]==kernels["thread"]
        for a,b,c in zip(kernels["new"],kernels["off"],kernels["thread"],strict=True):
            parts.append(dict(pr=p,cubin=a["cubin"],index=a["index"],arch=a["arch"],symbol=a["symbol"],size=a["size"],
                              new=a["text"],off=b["text"],thread=c["text"]))
    write_csv(RESULTS/BUILD,rows)
    write_csv(RESULTS/DEVICE,parts)
    check(installed=True)
    print("Verified identical device text",len(parts),sum(x["size"] for x in parts),"bytes")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--reuse",action="store_true")
    build(cli.parse_args().reuse)
