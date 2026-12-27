"""Same scores, same answer, same arguments, different order of the excluded values."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
from .build import HERE
from .design import read
from .framework_design import ATTEMPT
from .stats import write_csv

GRID=HERE/"tail_order_grid.csv"
WIDTHS=(8192,32768,131072,262144)
BLOCK=1024
WARP_GROUP=256
KS=(1,2,4,5,8,16,20,32,33,50,64,128,256)
PRS=(10009,21087,30403,40941,45312,78409)
ORDERS=("rise","fall","mix","half")
ARMS=("old","aa","new")
PREP={"cold":"evict","repeat":"repeat"}


def cases():
    out=[]
    for p in PRS:
        for m in ((1,2) if p==40941 else (1,)):
            ks=sorted(set(KS)|set(range(1,65))) if (m,p)==(1,40941) else KS
            for n,k in product(WIDTHS,ks):
                if p==78409 and k==1:
                    continue
                out.append(dict(pr=p,op="topk",index=len(out),core=int(m==1 and k in KS),
                                primary=int((p,m,n,k)==(40941,1,32768,32)),
                                m=m,n=n,k=k,t="f32",mode=1,inner=1,groups=1,flags=0))
    return out


def seed(p,r):
    return 9464115+8069143*r+1331591*PRS.index(p)


def schedule(p,r):
    rows=[x for x in cases() if x["pr"]==p]
    Random(seed(p,r)+251).shuffle(rows)
    return rows


def permutation(n,r):
    size=n//BLOCK-1
    assert n%BLOCK==0 and size>=7
    inc=list(range(size))
    dec=inc[::-1]
    half=inc[:size//2]+inc[size//2:][::-1]
    mix=inc.copy()
    rng=Random(1769251+683513*r+n)
    while mix in (inc,dec,half):
        rng.shuffle(mix)
    return {key:tuple(q+[size]) for key,q in zip(ORDERS,(inc,dec,mix,half))}


def inputs(m,n,r):
    rng=np.random.Generator(np.random.PCG64(5382657+r*43807+n))
    raw=np.broadcast_to(np.arange(1,n+1,dtype=np.float32),(m,n)).copy()
    # Use a different random order within each 256-value group.
    rng.permuted(raw.reshape(-1,WARP_GROUP),axis=1,out=raw.reshape(-1,WARP_GROUP))
    parts=raw.reshape(m,-1,BLOCK)
    return {key:np.ascontiguousarray(parts[:,ordinals,:]).reshape(m,n) for key,ordinals in permutation(n,r).items()}


def insertions(n,k,order,r):
    # In each aligned group of 256, all values belong to a common
    # interval. Intervals are disjoint and totally ordered by group ID.
    # Each parent thread consumes one value per interval in this order.
    from bisect import insort
    best=[]
    num=0
    for j in permutation(n,r)[order]:
        for q in range(j*4,j*4+4):
            if len(best)<min(k,5) or q>best[0]:
                num+=1
                insort(best,q)
                best=best[-min(k,5):]
    return num


def winners(raw,k):
    # All top 256 are in the final 256, with no ties.
    idx=(-raw[:,-WARP_GROUP:]).argsort(-1)[:,:k]+raw.shape[1]-WARP_GROUP
    v=np.take_along_axis(raw,idx,axis=1)
    return np.ascontiguousarray(idx.astype(np.int64)),np.ascontiguousarray(v)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def check(make=False):
    assert set(p for p,op in ATTEMPT.items() if op=="topk")==set(PRS)
    grid=cases()
    assert len(grid)==572 and sum(t["core"] for t in grid)==308 and sum(t["primary"] for t in grid)==1
    if make:
        assert not GRID.exists()
        write_csv(GRID,grid)
    assert read(GRID)==[{k:str(v) for k,v in t.items()} for t in grid]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    check(opt.write)
    print(len(cases()),{p:len(schedule(p,0)) for p in PRS})
