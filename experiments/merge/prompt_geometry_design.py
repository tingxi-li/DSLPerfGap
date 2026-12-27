"""Equal mathematical outputs across full-prefill grid and width changes."""
from itertools import product
from random import Random

LENGTHS=(2048,8192)
HEADS=(16,32)
RATIOS=(1,2,4,8)
WIDTHS=(64,128)
OLD=("old","aa","u1","m64","m64u1")
NEW=("new","bb","skip","key","value","both","bound")
ARMS=OLD+NEW
CELLS=tuple(product(LENGTHS,HEADS,RATIOS))
JOBS=tuple(product(WIDTHS,ARMS))
DUP={"old":"aa","new":"bb"}
BLOCKS=21
SCALE=1/8
SOURCE="01c22335baa03dbbc3ae662c76a089ff1c5b5742"


def seed(r):
    return 12797017+197633*r


def cases(r):
    cells=list(CELLS)
    Random(seed(r)+11).shuffle(cells)
    return cells


def specialize(text,arm):
    assert arm in NEW
    for key,targets in (("k",("key","both","bound")),("v",("value","both","bound"))):
        if arm in targets:
            anchor=f"stride_{key}_cache_3: tl.int64"
            assert text.count(anchor)==1
            text=text.replace(anchor,f"stride_{key}_cache_3: tl.constexpr")
    return text


def plan(h,ratio):
    assert h in HEADS and ratio in RATIOS
    q=[i for i in range(16) for j in range(h//16)]
    k=[i for i in range(2) for j in range(h//(2*ratio))]
    assert len(q)==h and len(k)==h//ratio
    assert all(q[i]//8==k[i//ratio] for i in range(h))
    return q,k


def label(d,a):
    assert (d,a) in JOBS
    return str(d)+"-"+a
