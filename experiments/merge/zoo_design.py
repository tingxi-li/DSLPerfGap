"""J3 structural and timing schedules, including all pairs of neighboring lengths."""
from math import prod
from random import Random

from .zoo_assets import MODELS,PANEL
from .zoo_inputs import REPS

SETTINGS=dict(cudnn_conv_algo_search="HEURISTIC",use_tf32="0",device_id="0")
CUSTOM={"int64":"StudyI64","int32":"StudyI32","float":"StudyF32"}
NAMES=("old","new","fix")
LOCAL=("old","aa","new","fix")
SITES={3:1,10:1,159:1,167:4,171:6}
DTYPE={3:"float",10:"int64",159:"float",167:"int32",171:"int32"}
BLOCKS=21
COPIES=32


def schedule():
    for i in PANEL:
        size=256 if i<100 else 300 if i<165 else 416
        yield i,1,size,"stock"
        if i in (1,2):
            yield i,1,size,"depth"
        if i in (157,159):
            yield i,1,size,"unfold"
        if i==159:
            yield i,2,size,"stock"
            yield i,4,size,"stock"
        if i==10:
            yield i,4,1024,"stock"
        if i==3:
            yield i,32,size,"stock"


def choices(label,total):
    if label in ("aa","old","new","fix"):
        return [NAMES.index("old" if label=="aa" else label)]*total
    assert label in ("first","half","last") and total in (4,6)
    subset={"first":[0],"half":list(range(total//2)),"last":[total-1]}[label]
    return [int(i in subset) for i in range(total)]


def encode(values):
    assert len(values)<=12 and all(x in range(len(NAMES)) for x in values)
    return sum(v<<(2*i) for i,v in enumerate(values))


def position(data):
    assert len(data)==27
    calls,last,width,d,n,m,x,y=data[:8]
    shape=data[8:8+d]
    repeat=data[16:16+d]
    out=[u*v for u,v in zip(shape,repeat,strict=True)]
    assert last in range(3) and width in (4,8) and sum(data[-3:])==calls
    assert 0<=x<32 and 0<=y<32 and x%width==y%width==0
    assert 0<d<=8 and min(shape+repeat)>=1 and prod(shape)==n and prod(out)==m
    return dict(calls=calls,last=last,width=width,shape=shape,repeats=repeat,out=out,
                xmod=x,ymod=y,hist=data[-3:])


def menu(i):
    assert i in MODELS
    if i==3:
        return [(b,256) for b in (1,4,32)]
    if i==10:
        return [(b,s) for b in (1,4) for s in (32,128,256,511,512,513,1023,1024,1025,2048)]
    if i==159:
        return [(b,300) for b in (1,2,4)]
    return [(1,s) for s in (320,416,608)]


def arms(i):
    scopes=("first","half","last") if i in (167,171) else ()
    return ("stock",*LOCAL,*scopes)


def seed(i,r):
    return 7710511+i*317+r*93911


def order(i,r):
    grid=[(b,s,j) for b,s in menu(i) for j in range(REPS)]
    Random(seed(i,r)).shuffle(grid)
    return grid


def graph_key(i):
    return (1,256 if i in (3,10) else 300 if i==159 else 416)
