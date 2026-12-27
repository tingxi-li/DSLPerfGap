"""Narrow interfaces to host-only variants. These are separate from the archived baseline."""
from functools import lru_cache
from .build import RESULTS
from .design import read
from .fw_variant import fw,selection


def validate(kind,root=RESULTS,on_device=False):
    docs=read(root/f"fw_{kind}_builds.csv")
    source={(int(x["pr"]),x["side"]):x for x in read(root/"framework_builds.csv")}
    assert [(int(x["pr"]),x["side"]) for x in docs]==selection(kind)
    for entry in docs:
        pr,side=int(entry["pr"]),entry["side"]
        original=source[pr,side]
        assert entry["variant"]==kind and entry["unmodified"]==original["source"]
        assert entry["source"]!=original["source"] and entry["library"]!=original["library"]
        for k in ("arch","compiler","files","flags","host","links","nvcc","op","revision","types"):
            assert entry[k]==original[k]
        if on_device:
            base=fw.DIRECTORY/kind/f"{pr}-{side}"
            for key,f in (("library","operator.so"),("source","operator.cu"),("exports","export.map")):
                assert fw.digest((base/f).read_bytes())==entry[key]
    return docs


@lru_cache(maxsize=None)
def library(kind,pr,side):
    import ctypes as ct
    from .framework import FW
    dll=ct.CDLL(str(fw.DIRECTORY/kind/f"{pr}-{side}"/"operator.so"),mode=ct.RTLD_LOCAL)
    dll.fw_launch.argtypes=[ct.POINTER(FW)]
    dll.fw_launch.restype=ct.c_int
    if kind=="properties":
        dll.fw_calls.argtypes=[]
        dll.fw_calls.restype=ct.c_int
    return dll
