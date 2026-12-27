"""Instantiate the historical Gather launcher for the int64 inputs of released classifiers."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

from .build import RESULTS
from .design import read
from .fw_variant import fw,edit
from .geometry_design import change
from .stats import write_csv

PR=72225
MANIFEST="bias_builds.csv"
STYLES={"parent":"old","landed":"new","control":"new"}


def manifest(root=RESULTS,full=False):
    docs=read(root/MANIFEST)
    baseline={u["side"]:u for u in read(root/"framework_builds.csv") if int(u["pr"])==PR}
    assert [t["variant"] for t in docs]==list(STYLES)
    for t in docs:
        key=t["variant"]
        ref=baseline[STYLES[key]]
        assert ref["source"]==t["unmodified"] and t["index_type"]=="int64_t"
        for k in ("pr","op","arch","compiler","files","flags","host","links","nvcc","revision","types","side","exports"):
            assert t[k]==ref[k]
        if full:
            home=fw.DIRECTORY/"bias"/key/f"{PR}-{t['side']}"
            for k,f in (("library","operator.so"),("source","operator.cu"),("exports","export.map")):
                assert t[k]==fw.digest((home/f).read_bytes())
    return docs


def build(key):
    item=fw.verify()
    side=STYLES[key]
    old=fw.Raw(item[PR],side)
    path="paddle/phi/kernels/gpu/gather_kernel.cu"
    raw=old(path)
    assert "GPUGather<T, int64_t>" in raw and "GatherV2CUDAFunction<T, int64_t>" in raw
    ref,=[t for t in read(RESULTS/"framework_builds.csv") if int(t["pr"])==PR and t["side"]==side]
    folder=fw.DIRECTORY/"bias"/key
    render=fw.code
    def widen(u):
        assert fw.digest(render(u))==ref["source"]
        z=replace(u,launch=edit(u.launch,"using U=int32_t;","using U=int64_t;"))
        if key=="control":
            z=change(PR,side,z)
        assert z.definitions==u.definitions
        return render(z)
    with patch.object(fw,"code",widen),patch.object(fw,"DIRECTORY",folder):
        result=fw.build(PR,side,item)
    return dict(**result,variant=key,unmodified=ref["source"],index_type="int64_t")


@lru_cache(maxsize=None)
def load(key):
    import ctypes as ct
    from .framework import FW
    loc=fw.DIRECTORY/"bias"/key/f"{PR}-{STYLES[key]}"/"operator.so"
    dll=ct.CDLL(str(loc),mode=ct.RTLD_LOCAL)
    dll.fw_launch.argtypes=[ct.POINTER(FW)]
    dll.fw_launch.restype=ct.c_int
    return dll.fw_launch


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--build",action="store_true")
    if parser.parse_args().build:
        write_csv(RESULTS/MANIFEST,[build(key) for key in STYLES])
    print(Counter(v["variant"] for v in manifest(full=True)))
