"""Frozen inputs, public aggregates, and test order for the additional LightLLM panel."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import ceil
from random import Random

from .light_frame import HERE, FRAME, verify
from .neighbors_budget_design import alternate, prioritize, POLICIES

GRID=HERE/"light_grid.csv"
LINKS=HERE/"light_edits.csv"
ORDER=HERE/"light_order.csv"
PUBLIC=HERE/"light_origins.csv"
ORIGINS={
    1675:((16,"36.77","16.79"),(64,"373.55","62.61"),(256,"1099.54","318.62")),
    1676:((16,"136.17","9.48"),(64,"184.07","18.54"),(256,"411.50","74.04")),
    1769:((1,"23.55","2.07"),(64,"24.80","2.10"),(256,"28.60","2.19")),
    1846:((1024,"93.3","61.7"),),
    1853:((32,"4.025","1.078"),(128,"4.083","1.287"),(768,"4.380","1.722"),(2048,"5.494","2.684")),
    1854:((8,"6.517","1.425"),(32,"8.036","2.205"),(128,"18.844","6.054")),
}
MAIN=(1675,1676,1769,1853,1854)
DEFAULT={
    1675:dict(vocab=129280,layout="s3",scores="normal"),
    1676:dict(vocab=129280,scores="normal"),
    1769:dict(width=3,accepted="uniform"),
    1846:dict(experts=288,k=8,scores="tie8"),
    1853:dict(dtype="int32",stride=1,lengths="uniform"),
    1854:dict(steps=6,hidden=5120,embed=128,stride=1,ids="uniform"),
}
# Declared stress domain. Local vocabulary and expert counts can be small shards.
LOWER={"rows":1,"vocab":128,"width":1,"experts":32,"k":1,"steps":1,"hidden":128,"embed":16}
# Additional controls are appended after the seven fixed integer proposals.
# Each changes exactly one parameter from a printed origin.
CONTROLS={
    1675:dict(rows=(7,8,9),vocab=(255,256,257,4040,8080,16160,32320,64640,129279,129281),
              layout=("s1","s6","contiguous","bias2"),scores=("tie","hot")),
    1676:dict(rows=(7,8,9),vocab=(2047,2048,2049,4040,8080,16160,32320,64640,129279,129281),
              scores=("tie","mask","hot")),
    1769:dict(rows=(41,42,43,44,85,86,127,128,129,1024,4096),
              width=(5,6,7,8),accepted=("first","last")),
    1846:dict(rows=(2,4,8,16,32,64,128,255,256,257,512,2048,4096),
              experts=(64,128,129,192,224,384,512,513),k=(2,3,6,10,12,16),
              scores=("unique","tie1","tie2","tie4","half","rare","all","normal")),
    1853:dict(rows=(63,64,65,255,256,257,1023,1024,1025,3072,4096,8192,16383,16384),
              dtype=("int64",),stride=(2,4),lengths=("flat","skew")),
    1854:dict(steps=(1,2,3,4,7,8),hidden=(511,512,513,1024,2048,3072,4608,8192),
              embed=(32,256,511,512,513),stride=(2,4),ids=("hot","one")),
}
PACK={1675:10,1676:10,1769:10,1846:10,1853:16,1854:16}
DIRECTIONS=("graph","packed","eager")


def encode(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True)


def printed():
    for p in FRAME:
        for i,(rows,old,new) in enumerate(ORIGINS[p]):
            n=14 if p in (1675,1676) else 11 if p in (1853,1854) else ""
            yield dict(pr=p,index=i,rows=rows,device="H200",before_us=old,after_us=new,
                       mapping="component" if p==1846 else "paired",
                       samples=n,calls=PACK[p] if n else "",replays=50 if n else "")


def launch_seed(p,r):
    return 1910027+100000*p+10007*r


def input_seed(p,r):
    return 100000*p+10000*r+3917


def path(p,q):
    """Shape and argument proxies available to a reviewer before any launches."""
    b=q["rows"]
    if p==1675:
        return f'{q["layout"]}/b{int(b%8>0)}/v{int(q["vocab"]%256>0)}'
    if p==1676:
        return f'c{int(q["vocab"]>2048)}/v{int(q["vocab"]%2048>0)}/{q["scores"]=="mask"}'
    if p==1769:
        return f'w{q["width"]}/t{int(b*q["width"]>128)}'
    if p==1846:
        e=q["experts"]
        bits=(e-1).bit_length()
        use=(q["k"]<=min(bits,(1<<bits)//32))
        rank=int(q["scores"][3:]) if q["scores"].startswith("tie") else None
        if not use:
            via="sort"
        elif rank is not None:
            via="fallback"+str(rank) if rank<=q["k"] else "partial"
        elif q["scores"]=="unique":
            via="partial"
        else:
            via=q["scores"]
        return f'{4 if b<=256 else 1}/{via}'
    if p==1853:
        return f'{q["dtype"]}/s{q["stride"]}/t{int(b>1024)}/p{int(b%1024>0)}'
    assert p==1854
    return f's{q["stride"]}/h{int(q["hidden"]%512>0)}/e{int(q["embed"]%512>0)}/a{int(q["steps"]>1)}'


def size(p,q):
    b=q["rows"]
    if p in (1675,1676):
        return b*((2 if p==1675 else 1)*q["vocab"]+2)
    if p==1769:
        return b*(2+6*4+6*q["width"])
    if p==1846:
        return b*(q["experts"]+2*q["k"])
    if p==1853:
        return 5*b+2
    return b*(1+q["steps"]*(1+2*q["hidden"]+q["embed"]))


def proposals(p,src):
    for axis,x in src.items():
        if axis not in LOWER:
            continue
        m=LOWER[axis]
        z=1<<(x.bit_length()-1)
        d=dict(minus=x-1,plus=x+1,half=max(m,x//2),small=m,
               power_down=z-1,power=z,power_up=z+1)
        for action,v in d.items():
            yield axis,action,v,v>=m
    for axis,u in CONTROLS[p].items():
        for v in u:
            yield axis,"control",v,True


def construct(p):
    sources=[dict(rows=r,**DEFAULT[p]) for r,_,_ in ORIGINS[p]]
    rows=sources.copy()
    ids={encode(q):i for i,q in enumerate(rows)}
    labels=["public"]*len(rows)
    edges=[]
    for i,q in enumerate(sources):
        for axis,action,value,legal in proposals(p,q):
            tag=encode({**q,axis:value})
            dest=""
            if legal:
                dest=ids.setdefault(tag,len(rows))
                if dest==len(rows):
                    rows.append({**q,axis:value})
                    labels.append("control" if action=="control" else "integer")
                elif dest>=len(sources) and action!="control":
                    labels[dest]="integer"
            status="below" if not legal else "public" if dest<len(sources) else "test"
            edges.append(dict(pr=p,index=i,axis=axis,action=action,start=q[axis],
                              value=value,target=dest,status=status))
    tasks=[dict(pr=p,index=i,source=labels[i],size=size(p,q),stratum=path(p,q),
                params=encode(q)) for i,q in enumerate(rows)]
    return tasks,edges


def schedules(p):
    tasks,edges=construct(p)
    extras=[t["index"] for t in tasks if t["source"]!="public"]
    low=sorted(extras,key=lambda j:(tasks[j]["size"],j))
    ext=list(alternate(low))
    orders=dict(minimum=low,maximum=low[::-1],extremes=ext)
    prop=[t for t in edges if t["status"]=="test"]
    orders["unit"]=prioritize((t["target"] for k in ("plus","minus") for t in prop if t["action"]==k),ext)
    pairs={}
    for t in prop:
        if t["action"].startswith("power"):
            pairs.setdefault((t["index"],t["axis"]),{})[t["action"]]=t["target"]
    binary=[v[k] for v in pairs.values() for k in ("power","power_up","power_down") if k in v]
    orders["boundary"]=prioritize(binary,ext)
    seen={t["stratum"] for t in tasks if t["source"]=="public"}
    fresh=[]
    for j in ext:
        if tasks[j]["stratum"] not in seen:
            fresh.append(j)
            seen.add(tasks[j]["stratum"])
    orders["path"]=prioritize(fresh,ext)
    orders["small"]=prioritize((t["target"] for t in prop if t["action"]=="small"),ext)
    assert len(extras)>=20 and tuple(orders)==POLICIES and all(sorted(t)==extras for t in orders.values())
    return orders,len(fresh)


def ledger():
    for p in FRAME:
        orders,novel=schedules(p)
        for j in sorted(orders["minimum"]):
            yield dict(pr=p,index=j,additional=novel,**{k:v.index(j)+1 for k,v in orders.items()})


def schedule(p,r):
    rows=construct(p)[0]
    Random(launch_seed(p,r)).shuffle(rows)
    return rows


def check(save=False):
    systems=[construct(p) for p in FRAME]
    grid=[t for g,e in systems for t in g]
    links=[t for g,e in systems for t in e]
    verify(GRID,grid,save)
    verify(LINKS,links,save)
    verify(ORDER,ledger(),save)
    verify(PUBLIC,printed(),save)
    return grid


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",action="store_true")
    grid=check(cli.parse_args().freeze)
    print(len(grid),Counter(t["source"] for t in grid),Counter(t["pr"] for t in grid))
