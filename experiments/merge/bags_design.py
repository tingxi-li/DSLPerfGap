"""Workload coordinates and predicted V2 branches. No timings enter the plan."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from random import Random

import numpy as np

from .bags_graphs import FIXED,ORDERS,ORIENTATIONS,describe
from .bags_source import PRS,EXAMPLES
from .build import RESULTS,HERE
from .design import read
from .stats import write_csv

GRID=HERE/"bags_grid.csv"
EDGES=HERE/"bags_pairs.csv"
DRY=HERE/"attempts/bags_preflight"
DIRECTORY=RESULTS/"bags"
SAMPLES=31
MODES={6835:1,7021:7}
ALL=("old","aa","new","off","thread")
PHASES=("write","repeat","module8","module64")
PRIMARY=(1,2,4,8,16,20,32,48,64,72,73)
SUB=(1,8,32,64,73)
POS=(1,8,32,64)
ACTUAL=(8,16,32,64)


def floor(length):
    assert length>0
    return 2048*(length//((length+31)//32))


def dispatch(bags,indices,bits):
    avg=indices//bags
    align=int(indices%bags==0 and avg*(bits//8)%64==0)
    cut=floor(avg)*(1+align) if avg else 0
    return dict(avg=avg,aligned=align,threshold=cut,new="thread" if avg<=2 or (avg<=72 and bags>=cut) else "warp")


def branch(t,a):
    return t["new"] if a=="new" else "thread" if a=="thread" else "warp"


def geometry(t,a,sm=108):
    n=t["bags"]
    single=branch(t,a)=="thread"
    block=[1024,1,1] if single else [32,8,1]
    work=1024 if single else 8
    return [min((n+work-1)//work,64*sm),1,1],block


def arms(phase):
    return ALL if phase in PHASES[:2] else ALL[:-1]


def phases(t):
    return PHASES if t["module"] else PHASES[:2]


def seed(p,r):
    assert p in PRS and r in range(4)
    return 5031991+10037*p+2137*r


def crossover(bits,length):
    assert length*(bits//8)%64==0
    c=floor(length)
    return c-1,c,c+1,2*c-1,2*c,2*c+1


def plan():
    by_key={}
    def obtain(p,b,length,bits=64,t=1,e=100000,g="",d=""):
        key=(p,b,length,bits,t,e,g,d)
        if key not in by_key:
            by_key[key]=dict(pr=p,batch=b,bags=b*t,length=length,bits=bits,tables=t,entries=e,graph=g,
                             orientation=d,shape="",origin=0,boundary=0)
        return by_key[key]
    for q in read(EXAMPLES):
        obtain(int(q["pr"]),int(q["batch"]),int(q["length"]),64,int(q["tables"]),int(q["entries"]))["origin"]=1
    for n in PRIMARY:
        obtain(6835,131072,n)["shape"]="main"
    for n in SUB:
        obtain(6835,32768,n)["shape"]="small"
        obtain(6835,131072,n,32)["shape"]="int32"
        obtain(7021,131072,n)["shape"]="trailing_mode"
    for bits in (64,32):
        for n in range(64//(bits//8),73,64//(bits//8)):
            for i,b in enumerate(crossover(bits,n)):
                obtain(7021,b,n,bits)["boundary"]=i+1
    for k,(b,m,h) in FIXED.items():
        for d in ORIENTATIONS:
            obtain(6835,b,0,64,1,b,k,d)
    groups=[]
    edges=[]
    count=0
    for gid,z in enumerate(by_key.values()):
        g=[]
        p=z["pr"]
        sites={}
        def case(name,q=1,run=0,padding=0,module=False):
            nonlocal count
            assert name not in sites
            data=z.copy()
            if padding or q!=1:
                data["origin"]=0
            used=FIXED[z["graph"]][1] if z["graph"] else z["bags"]*z["length"]
            t=dict(**data,group=gid,index=count,policy=name,spacing=q,chunk=run,used=used,
                   padding=padding,module=int(module),**dispatch(z["bags"],used+padding,z["bits"]))
            sites[name]=t
            g.append(t)
            count+=1
        def pair(tag,ref,target,spacing=1):
            a,b=sites[ref],sites[target]
            edges.append(dict(pr=p,group=gid,category=tag,source=a["index"],target=b["index"],
                              spacing=spacing,base=ref,alternative=target,module=int(a["module"] and b["module"]),
                              switch=int(a["new"]!=b["new"])))
        if z["graph"]:
            for name in ORDERS:
                case(name,module=True)
            pair("order","id","permuted")
            pair("order","id","sorted")
        else:
            pooled=z["shape"]=="main" and z["length"] in POS
            module=z["boundary"]==2 and z["bits"]==64 and z["length"] in ACTUAL
            case("constant",module=pooled or module)
            if z["shape"]:
                for q in (2,8,32):
                    cases=(1,2,4,8,16,32) if q==32 and z["shape"]=="main" else (1,32)
                    for k in cases:
                        case(f"q{q}g{k}",q,k,module=pooled and q!=2 and k in (1,32))
                    pair("histogram",f"q{q}g1",f"q{q}g32",q)
                    pair("length","constant",f"q{q}g1",q)
                if z["shape"]=="main":
                    case("mirror",32,1)
                    case("random",32,-1)
                    pair("mirror","q32g1","mirror",32)
                    pair("random","q32g1","random",32)
            if z["boundary"]:
                case("suffix",padding=1,module=module)
                pair("unused","constant","suffix")
        groups.append(g)
    return groups,edges


def schedule(p,r):
    groups=[g for g in plan()[0] if g[0]["pr"]==p]
    Random(seed(p,r)).shuffle(groups)
    return groups


def blocks(p,r,group,k,phase):
    rng=Random(seed(p,r)+13271*group+927587*PHASES.index(phase))
    names=[f'{t["index"]}:{a}' for t in k if phase in phases(t) for a in arms(phase)]
    assert names
    return [rng.sample(names,len(names)) for _ in range(SAMPLES)]


def lengths(t,r):
    assert not t["graph"]
    q,n,g=t["spacing"],t["bags"],t["chunk"]
    if q==1:
        return np.full(n,t["length"],dtype=np.int64)
    assert n%1024==0
    if g<0:
        rng=np.random.RandomState(98104+1937*r+t["group"])
        x=np.zeros((n//1024,1024),dtype=np.int64)
        for tile in x:
            tile[rng.choice(1024,1024//q,replace=False)]=t["length"]*q
        result=x.ravel()
    else:
        shift=31 if t["policy"]=="mirror" else 0
        result=(((np.arange(n)-shift)%(q*g)<g)*(t["length"]*q)).astype(np.int64)
    assert np.all(result.reshape(-1,1024).sum(axis=1)==t["length"]*1024)
    return result


def verify(save=False):
    groups,edges=plan()
    grid=[t for g in groups for t in g]
    assert sum(x["origin"] for x in grid)==21 and sum(x["padding"] for x in grid)==78
    assert sum(x["module"] for x in grid)==46
    for name,records in ((GRID,grid),(EDGES,edges)):
        if save:
            assert not name.exists()
            write_csv(name,records)
        assert read(name)==[{k:str(v) for k,v in t.items()} for t in records]
    return grid,edges


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--save",action="store_true")
    grid,pairs=verify(parser.parse_args().save)
    print("cases",len(grid),Counter(t["pr"] for t in grid),"groups",len({t["group"] for t in grid}))
    print("edges",len(pairs),Counter((t["category"],t["switch"]) for t in pairs))
    print("timed",sum(len(phases(t)) for t in grid),sum(len(arms(k)) for t in grid for k in phases(t)))
