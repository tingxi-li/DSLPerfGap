"""Construct the independent I–M grids from the frozen confirmation ledger."""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from math import prod
from pathlib import Path
from random import Random
import re

from .build import HERE, RESULTS
from .design import read
from .match import diff, encoded
from .stats import write_csv

FRAME = {28713:"I",4012:"J",4989:"J",11053:"J",46170:"K",122970:"K",
         144679:"K",43354:"L",151917:"L",4529:"M"}
MODULE = dict(zip("IJKLM",("ggml","ort","aten","lanes","lm")))
INPUT = HERE/"later_grid_inputs.csv"
FIELDS = "frame url pr op phase index dev parameters gain loss".split()
ARMS = ("old","aa","new")
LIMIT = 2**26


def extract(table):
    return [{k:t[k] for k in FIELDS} for t in read(Path(table)/"review_coordinates_inputs.csv")
            if t["harm"]=="1" and t["admitted"]=="1"]


def delta(a,b):
    """A location may be a list when the structure of that list changes."""
    assert a.keys()==b.keys()
    return [(name,complexity) for k in sorted(a)
            for name,x,y,complexity in diff(a[k],b[k],k)]


def metric(a,b,index):
    parts=delta(a,b)
    return sum(v for _,v in parts),len(parts),int(index)


def factors(pr,a,b):
    parts=delta(a,b)
    if pr==4989:
        shared=("extra[0][1]","shape[1]")
        assert a["axis"]==b["axis"]==0
        assert a["shape"][1]==a["extra"][0][1] and b["shape"][1]==b["extra"][0][1]
        assert set(shared)<={k for k,_ in parts}
        parts=[(k,v) for k,v in parts if k not in shared]+[("+".join(shared),True)]
    return sorted(parts)


def corner(a,b,axes,mask):
    assert 0<=mask<1<<len(axes)
    result=deepcopy(a)
    for i,(key,_) in enumerate(axes):
        if not (mask & (1<<i)):
            continue
        for leaf in key.split("+"):
            field,*indices=re.findall(r"[^\[\]]+",leaf)
            path=[field,*map(int,indices)]
            parent,target=result,b
            for k in path[:-1]:
                parent,target=parent[k],target[k]
            parent[path[-1]]=deepcopy(target[path[-1]])
    return result


def exclusion(pr,t):
    if pr==4989 and t["shape"][0]<t["extra"][0][0]:
        return "gather_count"
    if pr==11053 and prod(t["shape"])*prod(t["scale"][0])>LIMIT:
        return "tile_output"
    return ""


@lru_cache(maxsize=1)
def plans():
    rows=read(INPUT)
    menus=defaultdict(dict)
    for r in rows:
        p,i=int(r["pr"]),int(r["index"])
        assert r["frame"]==FRAME[p] and i not in menus[p] and bool(int(r["dev"]))==(i==0)
        assert r["gain"] in ("0","1") and r["loss"] in ("0","1")
        assert int(r["gain"])+int(r["loss"])<=1
        menus[p][i]=r
    assert menus.keys()==FRAME.keys()
    designs, membership, experiments=[],[],[]
    for p in FRAME:
        table=menus[p]
        assert set(table)==set(range(17)) and len({v["url"] for v in table.values()})==1
        ids={v["parameters"]:i for i,v in table.items()}
        assert len(ids)==17
        inputs={i:json.loads(v["parameters"]) for i,v in table.items() if i}
        gains=[i for i in inputs if table[i]["gain"]=="1"]
        losses=[i for i in inputs if table[i]["loss"]=="1"]
        assert gains and losses
        selected={}
        for i in sorted(losses):
            a=inputs[i]
            j=min(gains,key=lambda j:metric(a,inputs[j],j))
            b=inputs[j]
            factors_here=factors(p,a,b)
            n=1<<len(factors_here)
            tags=dict(frame=FRAME[p],pr=p,op=table[i]["op"],loss=i,gain=j)
            valid=0
            for m in range(n):
                params=corner(a,b,factors_here,m)
                assert m!=0 or params==a
                assert m!=n-1 or params==b
                key=encoded(params)
                why=exclusion(p,params)
                index=None
                if not why:
                    if key not in selected:
                        selected[key]=len(selected)
                        experiments.append(dict(frame=FRAME[p],pr=p,index=selected[key],op=table[i]["op"],
                                                phase=table[i]["phase"],original=ids.get(key),parameters=key))
                    valid+=1
                    index=selected[key]
                assert not why or m not in (0,n-1)
                membership.append(dict(**tags,mask=m,index=index,excluded=why,original=ids.get(key),parameters=key))
            designs.append(dict(**tags,url=table[i]["url"],dimensions=encoded(factors_here),
                                factors=len(factors_here),compound=sum(t for _,t in factors_here),
                                planned=n,valid=valid))
    assert len(designs)==22
    return designs,membership,experiments


def seed(p,r,smoke=False):
    return 710_821_008 + p*13 + r + (6_000_000 if smoke else 0)


def draw_id(r,smoke=False):
    return r+(201 if smoke else 101)


def schedule(p,r,smoke=False):
    order=[t for t in plans()[2] if t["pr"]==p]
    assert order and len(order)==len(set(v["parameters"] for v in order))
    Random(seed(p,r,smoke)).shuffle(order)
    return order


def spec(t):
    """Rebuild shape-dependent fields using the original study's dispatch functions."""
    p,frame,i=t["pr"],t["frame"],t["index"]
    v=json.loads(t["parameters"])
    assert frame==FRAME[p] and not exclusion(p,v)
    q=dict(pr=p,index=i,op=t["op"])
    if frame=="I":
        from .ggml_design import path
        n,m=v["n"],v["m"]
        assert (v["stride"],v["y"],v["z"],v["dist"],v["k"])==(1,1,1,"default",8) and n>=8
        return dict(**q,**v,rows=m,span=n,width=n,stratum=path(p,n,m,1,v["k"]))
    if frame=="J":
        from .ort_design import hot, indexed, tile
        shape=tuple(v["shape"])
        assert v["offset"]==0 and v["dtype"]=="f32" and v["dist"]=="random"
        if p==4012:
            assert 0<=v["axis"]<=len(shape)
            details=hot(shape,v["depth"],v["axis"],v["off"])
        elif p==4989:
            index,=v["extra"]
            details=indexed(shape,v["axis"],index[v["axis"]],index=v["bytes"])
            assert tuple(index)==details["out"]
        else:
            details=tile(shape,tuple(v["scale"][0]))
        assert prod(details["out"])<=LIMIT
        return dict(**q,**details,size=prod(details["out"]),control="",source_id=0)
    if frame=="K":
        from .aten_design import OFFSETS, item, route
        dims=tuple(v[s] for s in ("xoff","woff","boff"))
        layout,=[k for k,off in OFFSETS.items() if tuple(off)==dims]
        m,n,h,g=[v[s] for s in ("m","n","spatial","groups")]
        assert m*n*h<=LIMIT and (not g or n%g==0)
        pset=item(m,n,v["dtype"],layout,h,g,v["values"])
        old,new=[route(p,pset,a) for a in ("old","new")]
        rows=m*g if g else m
        width=(m*n*h)//rows
        return dict(**q,**v,source_id=0,layout=layout,size=m*n*h,rows=rows,width=width,
                    span=width,old=old,new=new,stratum=old+"-"+new)
    # Every L and M corner already has a complete historical descriptor.
    if frame=="L":
        from .lanes_design import grid
    else:
        from .lm_design import grid
    j=t["original"]
    assert isinstance(j,int) and j>0
    actual=grid(p)[j]
    assert actual["pr"]==p and actual["op"]==q["op"] and actual["index"]==j
    return dict(actual,index=i,source_id=0)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    cli=parser.parse_args()
    rows=extract(RESULTS/"tables")
    if cli.freeze:
        assert not INPUT.exists()
        write_csv(INPUT,rows)
    assert rows==read(INPUT)
    schemes,ledger,tests=plans()
    print("Pairs",len(schemes),"corners",len(ledger),"scheduled",len(tests))
    for p in FRAME:
        items=[z for z in tests if z["pr"]==p]
        print(p,len(items),"outside original",sum(v["original"] is None for v in items),
              "max",max(int(spec(v).get("size",0)) for v in items))
