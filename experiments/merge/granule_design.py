"""Follow up the small OneHot and GatherElements signals from J only."""
from argparse import ArgumentParser
from collections import Counter
from math import prod
from random import Random

from .build import HERE
from .design import read
from .granule_build import ARMS
from .ort_frame import OPS
from .ort_design import hot,indexed,grid as baseline,state,verify as original
from .stats import write_csv

GRID=HERE/"granule_grid.csv"
ROTATION=16
# layouts, calls, scratch before the event
MODES={"cold":(1,1,True),"repeat":(1,ROTATION,True),
       "rotate":(ROTATION,ROTATION,True),"steady":(1,ROTATION,False)}
FOUND={4012:1,4989:2}


def grid():
    out=[]
    def put(p,x,source,token,j=-1):
        which,width=x["opt"][:2]
        spec={k:x[k] for k in ("shape","out","extra","opt","dtype","dist","width","offset","stratum")}
        n=prod(x["shape"])
        size=prod(x["out"])
        assert x["offset"]==0 and x["dtype"]=="f32" and size<=32*2**20
        out.append(dict(pr=p,op=OPS[p],index=len(out),src=source,token=token,ref=j,
                        original=int(j==FOUND[p]),n=n,total=size,axis=which,
                        index_bytes=width if p==4989 else 8,depth=width if p==4012 else 0,
                        off=x["opt"][2] if p==4012 else 0,**spec))

    for pr in ARMS:
        for x in baseline(pr)[:17]:
            j=x["index"]
            put(pr,x,"core",pr*100+j,j)
    for n in (4,64,256,1024,4096):
        for d in (2,32,1024):
            for axis in (0,1):
                for off in (-1,0):
                    put(4012,hot((n,),d,axis,off),"depth",1000000+n*10000+d)
    for w in (7,8,9,16,24,32,47,48,49,64,127,128,129,256,512,1024,2048,4096,8192):
        for u,dist in enumerate(("joint","ordered")):
            for axis in (0,1):
                for size in (4,8):
                    x=(32,w)
                    put(4989,indexed(x,axis,x[axis],dist,index=size),"shape",50000000+10*w+u)
    for mid in (256,512,1024,1536,2048,4096,8192,16384,32768,65536):
        for count in (mid-1,mid,mid+1):
            put(4989,indexed((count,1),0,count,"ordered",index=4),"edge",60000000+count)
    return out


def seed(r):
    return 60918+r*527381


def draws(r,x):
    return seed(r)+x["token"]


def schedule(r):
    values=grid()
    Random(seed(r)).shuffle(values)
    return values


def verify(write=False):
    original()
    spec=[state(x) for x in grid()]
    assert Counter(z["src"] for z in spec)==dict(core=34,depth=60,shape=152,edge=30)
    assert len({z["token"] for z in spec})==34+15+38+30
    assert sum(z["original"] for z in spec)==2
    if write:
        write_csv(GRID,spec)
    assert read(GRID)==[{k:str(v) for k,v in z.items()} for z in spec]
    return spec


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    print("Workload count",len(verify(p.parse_args().record)))
