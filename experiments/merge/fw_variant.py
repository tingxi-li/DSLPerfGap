"""Build explicitly labelled host-only controls against the recorded source and flags."""
from argparse import ArgumentParser
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from . import framework_build as fw
from .build import HERE,RESULTS
from .design import read
from .framework_build import edit
from .stats import write_csv

METER=r"""
// Only explicit property reads inside this translation unit are counted.
// No CUDA symbol interposition. Single caller and one device per process.
static thread_local int fw_total=0;
static thread_local bool fw_use_copy=false;
static thread_local int fw_saved=-1;
static thread_local cudaDeviceProp fw_description;

static inline cudaError_t recorded_device_properties(cudaDeviceProp* out, int device) {
    ++fw_total;
    if (!fw_use_copy) return cudaGetDeviceProperties(out,device);
    if (fw_saved!=device) {
        auto code=cudaGetDeviceProperties(&fw_description,device);
        if (code!=cudaSuccess) return code;
        fw_saved=device;
    }
    *out=fw_description;
    return cudaSuccess;
}
extern "C" int fw_calls() { return fw_total; }
"""
CONFIG=r"""
  FW q=*params;
  fw_use_copy=(q.flags&0x40000000)!=0;
  q.flags&=~0x40000000;
  fw_total=0;
"""


def alter(pr,side,unit,kind):
    if kind=="properties":
        return replace(unit,definitions=METER+unit.definitions.replace("cudaGetDeviceProperties(","recorded_device_properties("),
                        launch=unit.launch.replace("cudaGetDeviceProperties(","recorded_device_properties("))
    if kind=="geometry":
        from .geometry_design import change
        return change(pr,side,unit)
    raise ValueError(kind)


def rewrite(pr,side,unit,kind,parent,renderer=fw.code):
    initial=renderer(unit)
    assert fw.digest(initial)==parent["source"]
    changed=renderer(alter(pr,side,unit,kind))
    if kind=="properties":
        assert changed.count("cudaGetDeviceProperties(")==2
        assert changed.count("recorded_device_properties(")==initial.count("cudaGetDeviceProperties(")+1
        changed=edit(changed,"  const FW& q=*params;",CONFIG)
    return changed


def variant(pr,side,kind):
    from .framework_frame import verify
    original=read(RESULTS/"framework_builds.csv")
    parent,=[t for t in original if int(t["pr"])==pr and t["side"]==side]
    entries=verify()
    folder=fw.DIRECTORY/kind
    exports=fw.VERSION
    if kind=="properties":
        exports=exports.replace("fw_launch;","fw_launch; fw_calls;")
    def render(unit):
        return rewrite(pr,side,unit,kind,parent)
    with patch.object(fw,"code",render),patch.object(fw,"DIRECTORY",folder),patch.object(fw,"VERSION",exports):
        result=fw.build(pr,side,entries)
    for k in ("arch","compiler","files","flags","host","links","nvcc","op","revision","types"):
        assert result[k]==parent[k]
    return dict(**result,variant=kind,unmodified=parent["source"])


def selection(kind):
    if kind=="properties":
        from .burst_design import EXCLUDED
        return [(p,a) for p in sorted(fw.ATTEMPT) if p not in EXCLUDED for a in ("old","new")]
    if kind=="geometry":
        return [(p,"new") for p in (72225,72623)]
    raise ValueError(kind)


def main(kind,n):
    with ProcessPoolExecutor(max_workers=n) as pool:
        jobs={j:pool.submit(variant,*j,kind) for j in selection(kind)}
        result=[]
        for j,f in jobs.items():
            result.append(f.result())
            print(kind,*j,"built",flush=True)
    write_csv(RESULTS/f"fw_{kind}_builds.csv",result)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--kind",choices=("properties","geometry"),required=True)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args()
    main(a.kind,a.jobs)
