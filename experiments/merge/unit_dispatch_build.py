"""Change only the host dispatch of the two landed kernels with a unit reversal."""
from dataclasses import replace
import json
from unittest.mock import patch
from . import framework_build as fw,framework_paddle as pd
from .build import RESULTS
from .clean_code import package
from .framework_design import frame
from .design import read
from .stats import write_csv

TOP=45312
RMS=77098
TARGETS=(TOP,RMS)
DIRECTORY=fw.DIRECTORY/"unit_dispatch"
BUILD="unit_dispatch_builds.csv"
TEXT="unit_dispatch_sections.csv"


def alternate(pr,side,source):
    assert pr in TARGETS and side=="new"
    u=getattr(pd,"bind_"+pd.ATTEMPT[pr])(pr,side,source)
    src=u.launch
    if pr==TOP:
        key="switch (ops::getMaxLength(k))"
        host=fw.edit(src,key,"switch (q.flags == 0 ? ops::getMaxLength(k) : q.flags)")
        host="fw_require(q.flags == 0 || q.flags == 1 || q.flags == 2 || q.flags == 5);\n"+host
    else:
        host=fw.edit(src,"can_vec_scale2) {","can_vec_scale2 && q.flags == 0) {")
        host=fw.edit(host,"&& can_vec_scale) {","&& can_vec_scale && q.flags <= 1) {")
        host="fw_require(q.flags >= 0 && q.flags <= 2);\n"+host
    return replace(u,launch=host)


def validate(root=RESULTS,device=False):
    base={int(t["pr"]):t for t in read(root/"framework_builds.csv") if t["side"]=="new"}
    table=read(root/BUILD)
    parts=read(root/TEXT)
    assert tuple(int(x["pr"]) for x in table)==TARGETS
    for changed in table:
        p=int(changed["pr"])
        old=base[p]
        assert old.keys()==changed.keys()
        for k in changed:
            assert (changed[k]!=old[k])==(k in ("source","library")),(p,k)
        device_text=[v for v in parts if int(v["pr"])==p]
        assert device_text and all(v["historical"]==v["control"] and int(v["size"])>0 for v in device_text)
        assert len({(t["cubin"],t["index"]) for t in device_text})==len(device_text)
        if device:
            path=DIRECTORY/f"{p}-new"
            for k,f in (("source","operator.cu"),("library","operator.so"),("exports","export.map")):
                assert fw.digest((path/f).read_bytes())==changed[k]
            assert {k:str(v) for k,v in json.loads((path/"manifest.json").read_text()).items()}==changed
    return table,parts


def main():
    native=frame()
    with patch.object(pd,"generate",alternate),patch.object(fw,"DIRECTORY",DIRECTORY):
        builds=[fw.build(p,"new",native) for p in TARGETS]
    parts=[]
    for p in TARGETS:
        local=f"{p}-new/operator.so"
        a,hist=package(fw.DIRECTORY,local)
        b,ctrl=package(DIRECTORY,local)
        assert a["binary"]!=b["binary"] and a["host"]!=b["host"] and hist and hist==ctrl
        for x,y in zip(hist,ctrl,strict=True):
            parts.append(dict(pr=p,cubin=x["cubin"],index=x["index"],arch=x["arch"],symbol=x["symbol"],
                              size=x["size"],historical=x["text"],control=y["text"]))
    write_csv(RESULTS/BUILD,builds)
    write_csv(RESULTS/TEXT,parts)
    validate(device=True)
    print("Device text verified",len(parts),"sections",sum(t["size"] for t in parts),"bytes")


if __name__=="__main__":
    main()
