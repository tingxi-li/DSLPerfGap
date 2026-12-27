"""K3. Conditional interventions in two independent change pairs on the same path."""
from argparse import ArgumentParser
from random import Random

from .aten_design import ITEMSIZE,item,route as original
from .build import HERE
from .design import read
from .soft_build import FIRST,NEXT
from .stats import write_csv

GRID=HERE/"soft_grid.csv"
MODES={FIRST:{"o0":("old",0),"wide":("old",1),"n0":("new",0),
              "small":("new",1),"generic":("new",2),"small_generic":("new",3)},
       NEXT:{"n0":("new",0),"warp1024":("new",4),"no_reg":("new",8),"both":("new",12)}}
ARMS={p:("old","aa","new",*m) for p,m in MODES.items()}
PHASES=("evict","repeat")
EDGES=(1020,1023,1024,1025,1026,1027,1028,1031,1032,1152,1280,
       2047,2048,2049,2052,8192,8193,9212,9215,9216,9217,9220,12160,12252,12256)
# First name is the baseline. Second name is the alternative.
PAIRS={FIRST:(("old","new"),("old","wide"),("old","o0"),("new","n0"),("new","small"),
              ("new","generic"),("new","small_generic"),("old","small"),("old","small_generic"),
              ("small_generic","generic"),("small_generic","small"),("wide","generic"),("wide","new")),
       NEXT:(("old","new"),("new","n0"),("new","warp1024"),("new","no_reg"),("new","both"),
             ("old","warp1024"),("old","no_reg"),("old","both"),("both","warp1024"),("both","no_reg"))}


def spec(p,a):
    if a in ("old","aa","new"):
        return ("old" if a=="aa" else a),0
    return MODES[p][a]


def path(p,a,n,d="fp32",off=0):
    side,flags=spec(p,a)
    job=item(1,n,d,"x1" if off else "aligned")
    if p==FIRST:
        route=original(p,job,side)
        if flags&2 and route=="shared":
            route="general"
    else:
        if side=="old":
            route=original(p,job,"old")
        elif n<=(1024 if flags&4 else 2048):
            route="persistent"
        elif n<=9216 and not (flags&8):
            route="register"
        else:
            route=original(p,job,"old")
    if route=="persistent":
        return route,0,0
    b=1024
    size=ITEMSIZE[d]
    if p==FIRST and ((side=="old" and not flags&1) or (side=="new" and flags&1)):
        l=min(n//(16//size),1024)//2
        b=max(32,1<<(l-1).bit_length())
    shared=b*4 if p==FIRST and side=="old" else b//32*4
    if p==FIRST and side=="new" and not flags&2:
        # The old block may free enough reduction scratch for a shared kernel.
        eligible=(off==0 and n%(16//size)==0 and n<(49152-shared)//size)
        route="shared" if eligible else "general"
    if route=="shared":
        shared+=n*size
    return route,b,shared


def grid(p):
    # Stage 1 crosses each launch transition. Smaller row counts check
    # how much of each effect survives with fewer independent rows.
    probes=[(1024,n,d,0,"sweep") for n in EDGES for d in ("fp16","fp32","bf16")]
    probes.extend((m,n,"fp32",0,"rows") for m in (16,256,2048)
                  for n in (1024,1025,1028,1152,2048,2049,8192,9215,9216,9217,12160))
    probes.extend((1024,n,d,1,"offset") for d in ("fp16","fp32") for n in
                  (1024,1025,1028,1152,2048,2049,8192,9215,9216,9217,12160))
    assert len({x[:4] for x in probes})==len(probes)
    out=[]
    for i,(m,n,d,off,stage) in enumerate(probes):
        a=dict(pr=p,index=i,m=m,n=n,dtype=d,xoff=off,stage=stage,op="softmax")
        for arm in ARMS[p]:
            a[arm]="/".join(map(str,path(p,arm,n,d,off)))
        out.append(a)
    return out


def seed(p,r):
    return 32881+p*7+312917*r


def draw(q,r):
    # Same draw across address contrasts and PRs.
    return r*500_000_000+q["m"]*100000+q["n"]


def sequence(p,r):
    z=grid(p)
    Random(seed(p,r)).shuffle(z)
    return z


def verify(write=False):
    z=[q for p in ARMS for q in grid(p)]
    if write:
        write_csv(GRID,z)
    for q,t in zip(z,read(GRID),strict=True):
        assert set(q)<=set(t) and all(str(q.get(k,""))==v for k,v in t.items())
    return z


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    print(len(verify(cli.parse_args().record)))
