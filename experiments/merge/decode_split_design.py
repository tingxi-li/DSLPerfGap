"""M2d. Vary split assignment, launch count and read extent independently."""
from itertools import product
from random import Random

from .backend_design import MODELS, PAGE, grid, request_order
from .lm_design import cdiv

BASE=(64,65,128,512,1024,4096,9216)
LENGTHS=(64,65,128,255,256,257,512,1024,2048,4096,4097,9216)
REPEATS=(1,16)
BLOCKS=31
SIZES=(4,8,16,32,64)
NORMAL=("old","aa","undo","s8","s16","s32","new","bb")
FAMILY=("few","read","both")
DUP={"old":"aa","new":"bb"}
CROSSED={(64,64):"new",(4,64):"few",(64,4):"read",(4,4):"both"}


def coverage(n,s):
    pages=cdiv(n,PAGE)
    width=cdiv(pages,s)
    used=cdiv(pages,width)
    assert 1<=used<=s and 0<(pages-(used-1)*width)<=width
    return dict(pages=pages,width=width,used=used,empty=s-used)


def variants(n):
    return (*NORMAL,*FAMILY) if n<=4*PAGE else NORMAL


def setting(n,arm):
    assert arm in variants(n)
    s={"old":4,"aa":4,"undo":4,"s8":8,"s16":16,"s32":32}.get(arm,64)
    g=4 if arm in ("few","both") else s
    m=4 if arm in ("read","both") else s
    info=coverage(n,s)
    assert info["used"]<=min(g,m)
    return dict(s=s,grid=g,read=m,**info)


def seed(k,r):
    return 9201137+MODELS.index(k)*315017+2642031*r


def points(k):
    known={t["n"]:t for t in grid(k) if t["pr"]==3510 and t["q"]==1}
    assert tuple(known)==BASE
    for i,n in enumerate(LENGTHS):
        q=known.get(n)
        if q is None:
            q=dict(known[64],index=100+i,n=n,prefix=n-1,pages=cdiv(n,PAGE)+1)
        yield q


def schedule(k,r,smoke=False):
    q=list(points(k))
    Random(seed(k,r)+223).shuffle(q)
    return [(v,request_order(k,r,v["n"],1)[:1 if smoke else 5]) for v in q]


def contrasts(n):
    # (A - B) - (C - D) where a second pair is provided.
    yield "change",("new","old")
    yield "old_dup",("aa","old")
    yield "new_dup",("bb","new")
    yield "restored",("undo","old")
    for s in (8,16,32):
        yield "from4_"+str(s),("s"+str(s),"old")
        yield "to64_"+str(s),("new","s"+str(s))
    if n<=4*PAGE:
        yield "grid_at64",("new","few")
        yield "grid_at4",("read","both")
        yield "read_at64",("new","read")
        yield "read_at4",("few","both")
        yield "interaction",("new","few","read","both")
        yield "joint",("new","both")
        yield "residual",("both","old")


def alter(key,values):
    choices=[(a,DUP[a]) if a in DUP and not key.endswith("_dup") else (a,) for a in values]
    return list(product(*choices))
