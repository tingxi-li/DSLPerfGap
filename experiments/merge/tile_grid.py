"""Parent-kernel factorial control for RMSNorm (Git #2308)."""
from itertools import product

FACT=dict(x="x_stride_r",y="y_stride_r",n="N")
MASK=("", "x", "y", "n", "xy", "xn", "yn", "xyn")
API=("old","aa","new")
CORE=("small","large")
DIMS=("m","center","offset","n")
VERSIONS=("evict","repeat")


def grid(short=False):
    if short:
        yield from [(16,32768,t) for t in (0,1,16)]
    else:
        yield from product((16,128), (4096,8192,16384,32768), (-16,-1,0,1,16))


def names(offset):
    return {stem+omit:(j,omit) for j,stem in enumerate(CORE,start=1)
            if j==2 or offset<=0 for omit in (MASK if offset==0 else ("","xyn"))}


def compare_to(offset):
    actual="large" if offset>0 else "small"
    yield from (("old","aa"),("old","new"),("old",actual))
    for arm,(multiple,omit) in names(offset).items():
        if omit:
            yield CORE[multiple-1],arm
        if multiple==2 and offset<=0:
            yield "small"+omit,arm
