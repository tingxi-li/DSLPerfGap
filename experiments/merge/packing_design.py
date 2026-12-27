"""O2. Two orthogonal assignments of rows to the same original binary launches."""
from hashlib import sha256
from random import Random

import numpy as np

N=1<<20
T=512
GRID=N//T
ITER=32
W=N//ITER
PATTERNS=("packed","interleaved","rot_packed","rot_interleaved")
ARMS=("old","aa","new")
ROUNDS=31


def seed(r):
    return 433542000+r


def factorial():
    pairs=[(4,1)]+[(m,d) for m in (1,2,4,8,16) for d in (2,4,8,16,32)]
    return [dict(index=i,m=m,d=d,h=m*d,n=N,length=N*m,grid=GRID,threads=T)
            for i,(m,d) in enumerate(pairs)]


def sequence(r):
    out=factorial()
    Random(seed(r)+1).shuffle(out)
    return out


def pack(q,name):
    assert name in PATTERNS
    d=q["d"]
    p=np.arange(T)
    base=p<T//d if name.endswith("packed") else p%d==0
    step=T//d if name.endswith("packed") else 1
    v=np.empty((ITER,W//T,T),dtype="<i8")
    for t in range(ITER):
        v[t]=np.roll(base,t*step if name.startswith("rot_") else 0)*q["h"]
    return v.reshape(-1)


def metrics(v,width):
    assert width in (1,32)
    # Each physical warp handles either 32 rows once or one row on each step.
    serial=v.reshape(width,W,32//width).max(axis=-1)
    work=((serial+width-1)//width).sum(axis=0)
    blocks=work.reshape(GRID,T//32).max(axis=-1)
    return dict(warps=int(np.count_nonzero(work)),maximum=int(work.max()),
                loops=int(work.sum()),blocks=int(np.count_nonzero(blocks)))


def digest(v):
    return sha256(v.tobytes()).hexdigest()


def check(q,name,v):
    d,m,h=q["d"],q["m"],q["h"]
    assert v.shape==(N,) and v.dtype==np.dtype("<i8") and h==d*m
    assert np.all((v==0)|(v==h)) and np.all(v.reshape(-1,T).sum(axis=-1)==T*m)
    assert np.count_nonzero(v)==N//d
    limit=32//d if name.startswith("rot_") else 32
    assert np.all(np.isin(np.count_nonzero(v.reshape(ITER,W),axis=0),[0,limit]))
    active=max(GRID,W//d) if name.endswith("packed") else W
    old=metrics(v,1)
    new=metrics(v,32)
    assert old==dict(warps=active,maximum=h,loops=active*h,blocks=GRID)
    rounds=(h+31)//32
    assert new["warps"]==N//d//limit and new["maximum"]==limit*rounds
    assert new["loops"]==N//d*rounds
    return dict(pattern=name,counts=digest(v),bag=digest(np.sort(v)),**{
        label+"_"+k:x for label,values in (("old",old),("new",new)) for k,x in values.items()})


def profiles(q):
    z={key:check(q,key,pack(q,key)) for key in PATTERNS}
    assert len({t["counts"] for t in z.values()})==(1 if q["d"]==1 else 4)
    assert len({t["bag"] for t in z.values()})==1
    return z
