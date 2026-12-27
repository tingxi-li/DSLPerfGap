"""Mechanism replications in three Paddle changes. Shapes and controls are fixed before timing."""
from collections import Counter
from itertools import product
from random import Random
from .build import HERE
from .design import read
from .framework_design import grid
from .fw_dispatch_build import PRS
from .stats import write_csv

GRID=HERE/"fw_dispatch_grid.csv"
PHASES={"cold":"evict","repeat":"repeat"}
KNOBS={
    38602:dict(twin=0,x16=16+32*1024,x8=8+32*1024,x4=4+32*1024,x1=1+32*1024,
               x4y64=4+64*1024,x4y128=4+128*1024,x4wide=4+256*1024),
    78321:dict(twin=0,bypass=2,legacy=4,compat=6,generic=8),
    78409:dict(twin=0,single=1,multi=2)}
ARMS={k:("old","aa","new",*v) for k,v in KNOBS.items()}
THRESHOLDS=((20,20000),(40,10000),(80,8000),(199,5000),(799,3000),(4000,800),(2**32-1,400))
# For the natural launch cap. Only on devices where CUB supports ScanByKey.
WIDTHS=(1024,1152,1536,2048,3072,4096,5120,8192)
OFFSETS=(-4,-1,0,1,4)
TOP_HEIGHTS=(1,20,21,40,41,80,81,199,200,512,799,800,4000,4001,4096)


def knob(c,name):
    if name=="x4wide":
        return 4+min(c["n"],256)*1024
    return KNOBS[c["pr"]][name]


def cutoff(m):
    return next(n for maxrows,n in THRESHOLDS if m<=maxrows)


def soft():
    # Fixed nominal values per output vector, crossed with aggregate
    # independent reductions (m*inner). Avoid incomplete reduction groups.
    for t,m,n,w in product(("f16","f32"),(1,4,32),(256,1024,4096),(32,64,128,512,1024)):
        if m*n*w<=1<<24:
            yield ("factor",t,m,n,w,1,0,0)
    # Same N*inner and same logical volume, but fewer independent reductions.
    for t,m,n in product(("f16","f32"),(1,8),(256,512,1024,2048,4096,8192,16384)):
        yield ("volume",t,m,n,524288//n,1,0,0)
    # Revisit the author anchor and the loss input, including their neighbors.
    for t in ("f16","f32"):
        yield ("author",t,1,128,32768,1,0,0)
    for t,n,w in product(("f16","f32"),(256,1024,4096),(2048,4096)):
        yield ("long",t,1,n,w,1,0,0)


def cases(pr):
    assert pr in PRS
    panel={}
    if pr==38602:
        for group,t,m,n,w,k,z,u in soft():
            panel[t,m,n,w,k]=group,z,u
    if pr==78321:
        for t,m,center,d in product(("f16","bf16","f32"),(8,1024),WIDTHS,OFFSETS):
            panel[t,m,center+d,1,1]="boundary",center,d
        for x in grid(78321):
            if x["public"]:
                panel.setdefault((x["t"],x["m"],x["n"],1,1),("author",x["n"],0))
    if pr==78409:
        for m,d,k in product(TOP_HEIGHTS,(-1,0,1),(2,8,16,32,64)):
            panel["f32",m,cutoff(m)+d,1,k]="threshold",cutoff(m),d
        # Fixed n across both sides of the row-count cut. Keep k constant.
        for (limit,big),(_,small) in zip(THRESHOLDS,THRESHOLDS[1:]):
            n=(big+small)//2
            for m,k in product((limit,limit+1),(8,16,64)):
                panel["f32",m,n,1,k]="rows",limit,m-limit
        for m,n,k in product((512,4096),(1024,2048),(2,8,16,32,64,128)):
            panel["f32",m,n,1,k]="reported",n,0
    ids={(x["t"],x["m"],x["n"],x["inner"],x["k"]):x for x in grid(pr)}
    result=[]
    for i,((t,m,n,w,k),(tag,center,d)) in enumerate(panel.items()):
        prev=ids.get((t,m,n,w,k),{})
        result.append(dict(pr=pr,index=i,op={38602:"softmax",78321:"layer",78409:"topk"}[pr],
                           t=t,m=m,n=n,inner=w,k=k,groups=1,mode=int(pr==78409),dist="iid",flags=0,
                           panel=tag,center=center,offset=d,source=prev.get("index",-1),
                           public=prev.get("public",0),size=m*n*w,
                           volume=int(pr==38602 and n*w==524288),
                           width_rule=int(pr==78321 and n>1024 and n.bit_count()!=1),
                           multiblock=int(pr==78409 and n>=cutoff(m))))
    return result


def seed(pr,r):
    return 2798449+6712291*r+pr


def value_seed(c,r):
    # Same random input tensor when varying k, and the same flat values for
    # the equal-volume pairs. Check hashes at reconstruction.
    v=c["index"]
    if c["pr"]==78409:
        v=4000000+32768*c["m"]+c["n"]
    elif c["volume"]:
        v=880000+c["m"]
    if c["pr"]==78321:
        v=1800000+c["n"]+25000*(8,1024,512,6996,8192,9052,4096,16384).index(c["m"])
    return 10**9*(r+15)+v


def order(pr,r):
    items=cases(pr)
    Random(seed(pr,r)).shuffle(items)
    return items


def verify(write=False):
    all_rows=[x for pr in PRS for x in cases(pr)]
    assert len(all_rows)<1000
    for x in all_rows:
        p=x["pr"]
        if p==38602:
            assert x["inner"]%32==0 and x["n"]>=128
        if p==78409:
            assert 1<x["k"]<x["n"]//4
        value_seed(x,0)
    if write:
        write_csv(GRID,all_rows)
    assert read(GRID)==[{k:str(v) for k,v in t.items()} for t in all_rows]
    return all_rows


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    print(Counter((x["pr"],x["panel"]) for x in verify(p.parse_args().write)))
