"""O. Matched, exact-size manipulations of length and arrangement of runs."""
from argparse import ArgumentParser
from random import Random

import numpy as np

from .build import HERE
from .design import read
from .snap_build import WIDTHS
from .snap_sources import NAMES,ROOT,digest,verify
from .stats import write_csv

INDEX=HERE/"snap_grid.csv"
OPERANDS=("raw","even","permuted","sorted")
GROUPS=tuple("group"+str(x) for x in WIDTHS)
FILL=("old","aa","new","old_more","new_fewer")+GROUPS
PATH=("old","aa","new","stock")
PYG_INDEX="23431797051e60cf2db5ffc88ad78bc6afdc147bc0703261eb7f6e879a8f59aa"
PHASES=("fill","ptr")
ROUNDS=31


def seed(r):
    return 433540000+r


def grid(group,n):
    return min((n*group+511)//512,2048)


def define():
    for row in verify():
        for mode in OPERANDS:
            yield row["family"],row["name"],int(row["n"]),int(row["m"]),mode,0
    for n in (4096,32768,1048576):
        for k in range(2,13):
            for mode in (("clustered","periodic","permuted") if k>2 else ("even",)):
                yield "controlled","equal_load",n,4*n,mode,1<<k
    # One hub. Remove at most one edge from each other non-hub row.
    for h in (4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144):
        if h==4:
            continue  # already present as the all-four control above
        yield "controlled","one_hub",1048576,4*1048576,"hub",h
    # Same total size as the L proxy configuration and its L holdout.
    for n in (4096,1048576):
        yield "replay","anchor",n,1048576,"even",1048576//n


def counts(q):
    n,m,h=q["n"],q["m"],q["h"]
    mode,name=q["mode"],q["name"]
    if mode=="even":
        v=np.diff(np.arange(n+1,dtype="<i8")*m//n)
    elif name in NAMES:
        v=np.fromfile(ROOT/(name+".i64"),dtype="<i8")
        if mode=="sorted":
            v.sort()
    elif name=="one_hub":
        v=np.full(n,4,dtype="<i8")
        v[0]=h
        v[1:h-3]=3
    else:
        v=np.zeros(n,dtype="<i8")
        if mode=="periodic":
            v[::h//4]=h
        else:
            v[:m//h]=h
    if mode=="permuted":
        np.random.Generator(np.random.PCG64(seed(30)+q["index"])).shuffle(v)
    assert v.shape==(n,) and int(v.sum())==m and v.min()>=0
    return v


def describe(v):
    hot=v>0
    # Two static work proxies, not hardware measurements.
    return dict(nonzero=int(hot.sum()),longest=int(v.max()),max32=int(np.maximum.reduceat(
        v,np.arange(0,len(v),32)).sum()),warp_rounds=int(((v+31)//32).sum()),
        counts=digest(v.tobytes()),bag=digest(np.sort(v).tobytes()))


def rows():
    for i,(family,name,n,m,mode,h) in enumerate(define()):
        yield dict(index=i,family=family,name=name,n=n,m=m,mode=mode,h=h,old_grid=grid(1,n),
                   new_grid=grid(32,n),use_ptr=int(mode=="raw" or family=="replay"))


def design(record=False):
    if record:
        write_csv(INDEX,[{**q,**describe(counts(q))} for q in rows()])
    tab=read(INDEX)
    assert len(tab)==151
    sources={z["name"]:z for z in verify()}
    seen={}
    result=[]
    for q,item in zip(rows(),tab,strict=True):
        assert all(item[k]==str(v) for k,v in q.items())
        q.update({k:int(item[k]) for k in ("nonzero","longest","max32","warp_rounds")})
        q.update({k:item[k] for k in ("counts","bag")})
        n,m,mode,name,h=q["n"],q["m"],q["mode"],q["name"],q["h"]
        assert 0<q["nonzero"]<=n and 0<q["longest"]<=q["max32"]<=m
        assert m<=32*q["max32"] and m<=32*q["warp_rounds"]<=32*m
        if mode=="raw":
            z=sources[name]
            assert q["counts"]==z["counts"] and q["longest"]==int(z["max"])
            assert q["nonzero"]==n-int(z["zero"])
        if mode=="even":
            assert q["longest"]==(m+n-1)//n
        if name=="equal_load":
            assert q["longest"]==h and q["nonzero"]==m//h
        if name=="one_hub":
            assert q["longest"]==h and q["nonzero"]==n
        key=name,n,h,mode=="even"
        assert seen.setdefault(key,q["bag"])==q["bag"]
        result.append(q)
    assert sum(q["use_ptr"] for q in result)==12
    return result


def sequence(r):
    cases=design()
    Random(seed(r)+3100).shuffle(cases)
    return cases


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    z=design(p.parse_args().record)
    print("Ready",len(z),"matched fill probes",sum(q["use_ptr"] for q in z),"ptr2index paths")
