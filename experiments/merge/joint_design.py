"""K4. Identical GroupNorm requests for two independently authored PRs."""
from argparse import ArgumentParser
from random import Random

from .aten_design import draw as kdraw, grid as kgrid
from .build import HERE
from .design import read
from .stats import write_csv

K=46170
L=1112
GRID=HERE/"joint_grid.csv"
THREADS=(32,64,128,256,512)
PT=("old","aa","new",*("b"+str(k) for k in THREADS))
LG=("l_old","l_aa","l_new","l_base","l_double")
ARMS=PT+LG
PHASES={"evict":1,"repeat":8}
PAIRS=(("old","new"),("l_old","l_new"),
       *(("new",a) for a in PT[3:]),*(("old",a) for a in PT[3:]),("b32","b512"),
       ("l_new","l_base"),("l_new","l_double"),("l_base","l_double"),
       ("l_old","l_base"),("l_old","l_double"))
# The exact K screen and its two neighbors for each observed alarm.
ORIGINAL=(0,7,8,9,13,14,15)


def grid():
    cells=[]
    def add(tag,m,g,c,b,d,s,*,idx=-1,series):
        h=b//c+s
        n=g*c
        z=dict(index=len(cells),stage=tag,series=series,parent=idx,m=m,n=n,groups=g,per_group=c,
               dtype=d,boundary=b,shift=s,width=c*h,spatial=h,rows=m*g,size=m*n*h,op="group",
               old="simple" if h<256 else "channel",
               new=("warp" if c*h<512 else "block")+("-1d" if h==1 else "-iter"),
               bx=32 if c*h<512 else 512,tile=b if s<=0 else b*2)
        assert b%c==0 and h>0 and z["tile"]==1<<((z["width"]-1).bit_length())
        assert z["size"]<2**31
        cells.append(z)
    num=0
    for d,edges in (("fp32",(256,512,1024,8192,16384)),("fp16",(256,512,1024))):
        for b in edges:
            for c in (1,4,16,64):
                for s in (-1,0,1):
                    add("edge",16,12,c,b,d,s,series=num)
                num+=1
    # Repeat W=512 at lower and higher grid sizes, fixed C/G=16.
    for d in ("fp32","fp16"):
        for m in (1,4,64,256):
            for s in (-1,0,1):
                add("rows",m,12,16,512,d,s,series=num)
            num+=1
    # Same arguments and generated tensors as the K screen. No prefix pairing here.
    known=kgrid(K)
    for i in ORIGINAL:
        v=known[i]
        b=64 if i==0 else 512
        c=v["n"]//v["groups"]
        add("replicate",v["m"],v["groups"],c,b,v["dtype"],v["spatial"]-b//c,idx=i,series=num)
        num+=1
        assert all(v[k]==cells[-1][k] for k in ("width","n","spatial","size","old","new"))
    assert len({(q["m"],q["groups"],q["n"],q["spatial"],q["dtype"]) for q in cells})==len(cells)
    return cells


def seed(r):
    return 2893501+r*180816


def draw(q,r):
    if q["parent"]>=0:
        return kdraw(kgrid(K)[q["parent"]],r)
    return 223974488+r*10000+q["series"]


def order(r):
    t=grid()
    Random(seed(r)).shuffle(t)
    return t


def verify(save=False):
    rows=grid()
    if save:
        write_csv(GRID,rows)
    for a,b in zip(rows,read(GRID),strict=True):
        assert {k:str(v) for k,v in a.items()}==b
    return rows


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    print("K4",len(verify(p.parse_args().record)),"shapes")
