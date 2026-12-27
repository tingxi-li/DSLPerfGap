"""Frozen input grid for two launch-limit edits. Independent of GPU libraries."""
from itertools import product
import math
from random import Random

from .build import HERE
from .design import read
from .stats import write_csv

GRID=HERE/"bounds_grid.csv"
EVIDENCE=HERE/"bounds_evidence.csv"
PARTS=("reported","rows","length","volume")
ARMS={"old":("prior",0),"aa":("prior",0),"cap":("prior",512),"new":("landed",0),
      "reverted":("reverted",0),"duplicate":("reverted",0),"cap2":("reverted",512),"before":("before_revert",0)}
EDGES={60314:("old","aa","cap","new"),63431:("reverted","duplicate","cap2","before")}
PREP={"cold":"evict","repeat":"repeat"}


def shapes():
    # Assign each tuple to a single first appearance. Retain the original rank.
    for row in read(EVIDENCE):
        shape=tuple(map(int,row["shape"].split("x")))
        p=int(row["source"])
        k=int(row["k"])
        if p==60314:
            for dt,sort in product((32,16),(1,0)):
                yield "reported",shape,dt,k,sort,p,int(row["id"]),0
        else:
            dt,mode=int(row["dtype"]),int(row["ordered"])
            for d in (dt,48-dt):
                for j in (k,32):
                    for s in ((mode,1-mode) if j<=2048 else (0,)):
                        yield "reported",shape,d,j,s,p,int(row["id"]),int((d,j,s)==(dt,k,mode))
    # Two deliberately different conditionings. Fix a width or a row count.
    for m,n,dt in product((1,5,20,60,107,108,109,216,432,1024,4096,16384,65536),
                          (512,1024,2048,32768,201600),(16,32)):
        if m*n<=2**25:
            yield "rows",(m,n),dt,32,1,0,0,0
    for m,n,dt in product((1,60,108,432,8192),(479,480,481,511,512,513,543,544,545,991,992,993,1023,1024,1025,
                                            2047,2048,2049),(16,32)):
        yield "length",(m,n),dt,32,1,0,0,0
    for n,dt in product((256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576),(16,32)):
        for k in sorted({32,n//8}):
            yield "volume",(2**22//n,n),dt,k,0,0,0,0


def cases():
    rows={}
    seeds={}
    for part,shape,dt,k,ordered,pr,external,match in shapes():
        key=(shape,dt,k,ordered)
        if key in rows:
            assert not pr
            continue
        count=math.prod(shape)
        token=seeds.setdefault((count,dt),len(seeds))
        s="x".join(map(str,shape))
        assert count<2**31 and k<=shape[-1] and (k<=2048 or not ordered)
        rows[key]=dict(index=len(rows),part=part,shape=s,m=count//shape[-1],n=shape[-1],count=count,
                       dtype=dt,k=k,ordered=ordered,source=pr,external=external,match=match,token=token)
    return list(rows.values())


def seed(part,r):
    return 525607+3871*PARTS.index(part)+2843319*r


def data_seed(c,r):
    return 206200359+12487117*r+c["token"]


def schedule(part,r):
    records=[q for q in cases() if q["part"]==part]
    Random(seed(part,r)).shuffle(records)
    return records


def check():
    rows=cases()
    assert read(GRID)==[{k:str(v) for k,v in x.items()} for x in rows]
    assert sum(x["match"] for x in rows)==4
    assert len(read(EVIDENCE))==12 and sum(t["source"]==60314 for t in rows)==32
    assert set(x["part"] for x in rows)==set(PARTS)
    return rows


if __name__=="__main__":
    from argparse import ArgumentParser
    from collections import Counter
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    if cli.parse_args().write:
        assert not GRID.exists()
        write_csv(GRID,cases())
    print(len(check()),Counter(q["part"] for q in cases()))
