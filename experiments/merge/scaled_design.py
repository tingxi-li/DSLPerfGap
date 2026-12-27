"""CPU-only cell enumeration for the two extensions to the CUB test."""
from itertools import product

import numpy as np

from .radix_design import windows
from .scaled_build import COUNT
from .stats import write_csv
from .build import HERE

RNG=(28687,97609,191021)
SIZES=(65536,262144,524288,786432,COUNT)
SOURCES=("original","prefix","million")
FAMILY=2*(len(SOURCES)*36*2+20*3+20*4)*2*2*2  # tails, comparisons, revisions, clocks, held runs


def ends(b,k):
    assert (b,k) in ((5,8),(5,32),(8,16),(8,32))
    return (b,b+1,8 if b==5 else 16)+((32,) if k==32 else ())


def design(panel):
    if panel=="tests":
        for s in SOURCES:
            for k in (8,16):
                for a,z,descending in windows(k):
                    yield dict(source=s,k=k,v=0,o=64,first=a,last=z,descending=descending)
    elif panel=="bounded":
        for b in (5,8):
            for k,v,n in product((8 if b==5 else 16,32),(0,32),SIZES):
                yield dict(source="bounded",k=k,v=v,o=32,n=n,first=0,last=b,descending=False,offset=0)
    else:
        raise ValueError(panel)


def draws(run,b):
    return np.random.default_rng(RNG[run]^b).integers(0,2**b,size=COUNT,dtype=np.int32)


def grid():
    for p in ("tests","bounded"):
        for idx,d in enumerate(design(p)):
            fields=ends(d["last"],d["k"]) if p=="bounded" else (d["last"],d["k"])
            yield dict(panel=p,index=idx,**d,ranges=",".join(map(str,fields)))


if __name__=="__main__":
    write_csv(HERE/"scaled_grid.csv",list(grid()))
