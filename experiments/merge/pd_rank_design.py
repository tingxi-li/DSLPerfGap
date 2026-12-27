"""Rank-only effects in the single post-fix Paddle change."""
from itertools import product
from random import Random
from .build import HERE
from .design import read
from .warper_design import VOCAB,KS

ORDERS=("old","aa","new","outer","historical","landed")
PREP=dict(cold="evict",repeat="repeat")
CASES=dict(vector=("new",("old","aa")),control=("outer",("old","aa")),
           original=("landed",("historical",)))


def settings():
    q=read(HERE/"framework_grid.csv")
    evidence=[t for t in q if t["pr"]=="40941" and t["extra"]=="0" and t["m"]=="1"]
    held=[(int(t["n"]),int(t["k"])) for t in evidence if t["public"]=="0"]
    public=[int(t["n"]) for t in evidence if t["public"]!="0"]
    other=[(int(t["n"]),int(t["k"])) for t in q if t["pr"]=="45312" and t["m"]=="1" and t["public"]!="0"]
    assert len(held)==10 and len(public)==3 and len(other)==4
    assert all(int(t["k"])==5000 for t in evidence if t["public"]!="0")
    cells=[]
    for topic,menu in (("held",held),("vector",product(public,(1,8,32,256,5000))),
                       ("matrix",other),("vocab",product(sorted(set(VOCAB.values())),KS))):
        for n,k in menu:
            cells.append(dict(index=len(cells),n=n,k=k,topic=topic,reported=int(topic=="vector" and k==5000)))
    assert len(cells)==len({(t["n"],t["k"]) for t in cells})==69
    return cells


def seed(r):
    return 36541296+r*47539109


def schedule(r):
    q=settings()
    Random(seed(r)+393).shuffle(q)
    return q


def arguments(t):
    return dict(pr=40941,op="topk",m=1,n=t["n"],k=t["k"],inner=1,t="f32",mode=1,groups=1,flags=0)


def values(n,k,r):
    import numpy as np
    from .tail_order_design import digest
    x=np.arange(1,n+1,dtype=np.float32)
    np.random.Generator(np.random.PCG64(seed(r)+40123*n)).shuffle(x)
    idx=np.ascontiguousarray(np.argsort(x)[-k:][::-1].astype(np.int64))
    v=x[idx]
    assert np.array_equal(v,np.arange(n,n-k,-1))
    return x,dict(a=idx,y=v),dict(x=digest(x),ids=digest(idx),scores=digest(v))


def confirm(c,nodes):
    from .framework_check import signature,validate
    assert set(nodes)==set(ORDERS)
    validate(arguments(c),{a:nodes[a] for a in ("old","aa","new")})
    result={a:signature(items,True) for a,items in nodes.items()}
    assert result["old"]==result["outer"]==result["historical"]==result["aa"]
    assert result["landed"]==result["new"]
    assert (result["old"]!=result["new"])==(c["n"]>=1024)
    h,=nodes["old"]
    assert "KeMatrixTopK" in h["kernel"] and h["grid"]==[1,1,1]
    return result
