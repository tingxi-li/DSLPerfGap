"""Fixed layouts for the softmax of real CoaT key tensors."""
from functools import lru_cache
from random import Random

from .build import HERE
from .design import read

WEIGHTS=HERE/"coat_weights.csv"
SITES=HERE/"coat_sites.csv"
MODELS=("lite_tiny","lite_mini","lite_small","lite_medium","lite_medium_384")
ALL=(*MODELS,"tiny","mini","small")
P=38602
LAYOUTS=("together","split")
DTYPES=("f32","f16")
BATCHES=(1,8)
KERNEL=("old","aa","new","twin","x4")
FULL=(*KERNEL,"first","rest")
SCOPES=("bare","packed")
ROUNDS=tuple(range(3))
REPS=9
VERSION="1.0.20"


def block(n,d):
    """Unmodified GetBlockDim from the merge, CUDA path."""
    width=1<<(d-1).bit_length()
    height=1<<(n-1).bit_length()
    x=min(width,32)
    y=min(height,1024//x)
    return min(width,1024//y),y


def groups(heads,n,d):
    """Allow only blocks with every x lane active even in the last column tile."""
    return [j for j in range(1,heads+1) if heads%j==0 and d*j%block(n,d*j)[0]==0]


@lru_cache(maxsize=None)
def entry(model):
    t,=[q for q in read(WEIGHTS) if q["key"]==model]
    assert t["model"]=="coat_"+model+".in1k" and t["repo"]=="timm/"+t["model"]
    assert len(t["sha256"])==64 and len(t["revision"])==40
    return t


@lru_cache(maxsize=None)
def sites(model):
    return [dict(t,**{k:int(t[k]) for k in ("site","heads","n","d","full","split")})
            for t in read(SITES) if t["model"]==model]


def spec(q,batch,dtype,layout):
    assert q["full"] and layout in LAYOUTS
    g=q["heads"] if layout=="together" else q["split"]
    m=batch*q["heads"]//g
    n=q["n"]
    w=q["d"]*g
    x,y=block(n,w)
    assert w%x==w%4==0 and x>4 and y in (32,64,128) and n>=y
    return dict(pr=P,op="softmax",m=m,n=n,inner=w,t=dtype,k=1,groups=1,flags=0,mode=0,
                size=m*n*w,g=g,bx=x,by=y)


def assign(arm,site):
    if arm=="first":
        return "new" if site==0 else "old"
    if arm=="rest":
        return "old" if site==0 else "new"
    assert arm in KERNEL
    return arm


def seed(model,r):
    return 117001731+100*MODELS.index(model)+r


def work(model,r):
    jobs=[(t,b) for t in DTYPES for b in BATCHES]
    Random(1234567+seed(model,r)).shuffle(jobs)
    return jobs


def images(r):
    frame=list(range(3925))
    Random(2414613).shuffle(frame)
    begin=2528+r*REPS*8
    return [frame[i:i+8] for i in range(begin,begin+8*REPS,8)]


def check():
    assert len(read(WEIGHTS))==len(ALL)
    for key in ALL:
        rows=sites(key)
        assert rows and [q["site"] for q in rows]==list(range(len(rows)))
        assert all(q["heads"]==8 for q in rows)
        for q in rows:
            gs=groups(q["heads"],q["n"],q["d"])
            assert bool(q["full"])==(8 in gs)
            assert q["split"]==min(gs,default=0)
        assert all(q["full"] for q in rows)==(key in MODELS)
        if key in MODELS:
            for q in rows:
                for layout in LAYOUTS:
                    spec(q,1,"f32",layout)
    assert len({i for r in range(4) for image in images(r) for i in image})==4*REPS*8
    return sum(len(sites(k)) for k in MODELS)
