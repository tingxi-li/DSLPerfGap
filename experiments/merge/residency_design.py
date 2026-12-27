"""A100-specific resource intervention on the earlier TopK binaries."""
from argparse import ArgumentParser
from itertools import product
from random import Random
from .build import HERE
from .design import read
from .stats import write_csv

GRID=HERE/"residency_grid.csv"
SM=108
ROWS=sorted([SM*j+d for j in range(1,9) for d in (-1,0,1,54)]+[5,60,1024,1080])
GROUPS={f"p{dt}n{n}":(dt,n) for dt,n in product((16,32),(4096,32768))}
ARMS={"old":("old",None),"aa":("old",None),"cap":("cap",None),"copy":("cap",None),
      "new":("new",None),"minus":("cap",-1),"four":("cap",0),"twin":("cap",0),
      "three":("cap",1),"pair":("cap",1),"low":("new",0),"replica":("new",0),"high":("new",1)}
CONTRAST={"total":("new","old","aa"),"launch":("cap","old","aa"),
          "declaration":("new","cap","copy"),"below":("minus","four","twin"),
          "restrict":("three","four","twin"),"placebo":("high","low","replica"),
          "before":("low","four","twin"),"after":("high","three","pair")}
PREP={"cold":"evict","repeat":"repeat"}


def cases():
    z=[]
    for (group,(dt,n)),m,ordered in product(GROUPS.items(),ROWS,(1,0)):
        w3=(m+SM*3-1)//(SM*3)
        w4=(m+SM*4-1)//(SM*4)
        primary=int(m==432 and dt==32 and n==32768 and ordered)
        z.append(dict(index=len(z),group=group,dtype=dt,m=m,n=n,shape=f"{m}x{n}",k=32,ordered=ordered,
                      waves3=w3,waves4=w4,extra=int(w3>w4),primary=primary))
    return z


def seed(group,r):
    return 7390508+417154*r+3402859*list(GROUPS).index(group)


def schedule(group,r):
    seq=[q for q in cases() if q["group"]==group]
    Random(seed(group,r)+91247).shuffle(seq)
    return seq


def check(write=False):
    values=cases()
    assert len(values)==288 and sum(t["primary"] for t in values)==1
    assert len(set(ROWS))==36 and len(ARMS)==13 and len(CONTRAST)==8
    assert {v for arm in CONTRAST.values() for v in arm}==set(ARMS)
    assert all(ARMS[k]==ARMS[d] for _,k,d in CONTRAST.values())
    if write:
        assert not GRID.exists()
        write_csv(GRID,values)
    assert read(GRID)==[{k:str(v) for k,v in t.items()} for t in values]
    return values


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    print(len(check(args.write)),sum(t["extra"] for t in cases()))
