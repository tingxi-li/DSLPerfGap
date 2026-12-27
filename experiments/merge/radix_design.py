"""Design of a reported and functional test study on a single CUB change."""
from itertools import product

from .build import RESULTS,HERE
from .design import read
from .stats import write_csv


def reported():
    seen=set()
    for r in read(HERE/"radix_public.csv"):
        if not int(r["affected"]):
            continue
        k=int(r["key"][1:])
        case = dict(k=k,o=int(r["o"]),v=int(r["v"]),n=int(r["n"]),
                    first=0,last=k,descending=False,entropy=r["entropy"],offset=0)
        ident=tuple(case.values())
        assert ident not in seen
        seen.add(ident)
        yield dict(case,line=int(r["line"]),note=int(r["note"]))
    assert len(seen)==208


def thresholds():
    return {(int(r["k"]),int(r["v"])):int(r["tile"]) for r in read(RESULTS/"radix_builds.csv")
            if r["arm"]=="old" and r["o"]=="32"}


def controlled():
    sizes = thresholds()
    for k,v in product((8,16,32),(0,32)):
        m=sizes[k,v]
        widths=range(1,k+1) if k<32 else (1,5,7,8,32)
        for n in (m-1,m,m+1,8192,65536,196608,1048576,16777216):
            for b in widths:
                yield dict(k=k,v=v,o=32,n=n,first=0,last=b,descending=False,entropy="1",
                           offset=0,threshold=m)


def windows(k):
    ends=(0,k//3,3*k//4,k)
    for a,b in product(ends,repeat=2):
        if a>b or (a==0 and b==k):
            continue
        for desc in (False,True):
            yield a,b,desc


def plan():
    for j,r in enumerate(reported()):
        yield dict(panel="reported",index=j,**r)
    for j,r in enumerate(controlled()):
        yield dict(panel="controlled",index=j,**r)
    for i,k in enumerate((8,16)):
        for j,(a,b,d) in enumerate(windows(k)):
            yield dict(panel="functional",index=18*i+j,k=k,o=64,v=0,first=a,last=b,descending=d,
                       entropy="C2H",n="Catch2",offset="Catch2")


if __name__=="__main__":
    v=list(plan())
    assert len(v)==208+464+36
    write_csv(HERE/"radix_grid.csv",v)
    print(len(v),"cases")
