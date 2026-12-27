"""Unmodified paged path on the two sides of a prefill change."""
from random import Random

from .backend_design import MODELS,grid,request_order

WARPS=(4,8,16)
ARMS=tuple(a+str(w) for a in ("old","aa","new") for w in WARPS)
SCOPE=("local","full")
SETTINGS=(64,1024,4096)


def decode(arm):
    assert arm in ARMS
    new=arm.startswith("new")
    return "new" if new else "old",int(arm[2:] if arm.startswith("aa") else arm[3:])


def plan(k):
    z=[x for x in grid(k) if x["pr"]==3465 and x["mode"]=="decode"]
    assert tuple(x["n"] for x in z)==SETTINGS
    assert all(not x["active"] and x["q"]==1 for x in z)
    return z


def seed(k,r):
    return 55342009+2181501*r+177113*MODELS.index(k)


def schedule(k,r):
    v=plan(k)
    Random(seed(k,r)+7).shuffle(v)
    return [(t,request_order(k,r,t["n"],1)) for t in v]


def pairs():
    for w in WARPS:
        yield "old"+str(w),"new"+str(w)
    for w in WARPS[1:]:
        for side in ("old","new"):
            yield side+"4",side+str(w)
        yield "old4","new"+str(w)
        yield "old"+str(w),"new4"
