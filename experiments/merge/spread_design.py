"""J3d. Constant work, variable vectorization and repetition partition."""
from random import Random

from .zoo_inputs import REPS

ENTRY=10
PARTITIONS=tuple(1<<i for i in range(10))
# Aligned and both neighbors, one size taking width two and two controls
# for B4 T1024 (same repeat factor per batch, same total tile size).
MENU=((1,1024),(1,2048),*((4,s) for s in (511,512,513,1022,1023,1024,1025)))
CANDIDATES=("scalar","cap2",*(f"split{p}" for p in PARTITIONS))
LOCAL=("merged","aa",*CANDIDATES)
MODEL=("merged","aa","scalar","split128")
# The bridge has three slots. The first two timing labels share one.
SLOTS={"merged":0,"aa":0,"scalar":1,"split128":2}


def seed(run):
    return 243801+30871*run


def order(run,smoke):
    cases=[(b,s,j) for b,s in MENU for j in range(1 if smoke else REPS)]
    if not smoke:
        Random(seed(run)).shuffle(cases)
    return cases


def geometry(size,arm):
    assert arm in LOCAL
    cap={"scalar":1,"cap2":2}.get(arm,4)
    vector=next(v for v in (4,2,1) if v<=cap and size%v==0)
    parts=int(arm[5:]) if arm.startswith("split") else 1
    return dict(vector=vector,gx=(size//vector+255)//256,gy=parts)


def segments(repeats,p):
    return tuple((repeats*i//p,repeats*(i+1)//p) for i in range(p))
