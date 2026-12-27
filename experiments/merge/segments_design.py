"""Before outcomes, cross integer sum work, segment count, and useful length."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from random import Random

import numpy as np

from .bags_design import verify as bags
from .bags_graphs import INFO
from .build import HERE,RESULTS
from .design import read
from .segments_source import PR,ROWS,BATCH
from .stats import write_csv,lower_rank

PHASES=("write","repeat","sync")
GROUPS=("test","long","threshold","lengths","lists")
FRAME=HERE/"segments_grid.csv"
PAIRS=HERE/"segments_pairs.csv"
ROOT=RESULTS/"segments"
DRY=HERE/"attempts/segments_preflight"
SIZES=(1,2,7,16,63,128,512,1024,2047,2048,2049,4096)
PATTERNS=("constant","q2g1","q2g32","q8g1","q8g32","q32g1","q32g32")
DTYPES=("i32","i64","f32")
SHAPES=("main","small","int32")
BLOCKS=31


def seed(r):
    assert r in range(4)
    return 692038177+31997*r


def number(n,m,dtype):
    assert n>0 and m>0 and dtype in DTYPES
    if dtype=="f32":
        return 1
    return max(1,min((n//m+4095)//4096,4096//m))


def phases(t):
    return PHASES if t["sync"] else PHASES[:2]


def arms(t,s):
    extra=[]
    if s!="sync" and t["dtype"]!="f32":
        if t["family"] in ("long","test","threshold"):
            extra.extend(("one","two"))
        if t["family"] in ("lengths","lists","test","threshold"):
            extra.append("skip")
    return ("old","aa","new",*extra)


def route(t,a):
    if a in ("aa","old","one"):
        return 1
    if a=="two":
        return 2
    assert a in ("new","skip")
    return t["y"]


def plan():
    menu=[]
    edges=[]
    index=0
    def start(kind,dtype,index_bits):
        g=[]
        by={}
        group=len(menu)
        menu.append(g)
        def item(key,count,n,*,batch=1,base=0,length=0,delta=0,add=0,pattern="",source=-1,sync=True):
            nonlocal index
            assert key not in by and n%batch==0
            row=dict(pr=PR,index=index,group=group,family=kind,dtype=dtype,bits=index_bits,key=key,
                     batch=batch,segments=count,values=n,base=base,length=length,delta=delta,added=add,
                     policy=pattern,origin=source,sync=int(sync),y=number(n,count,dtype))
            by[key]=row
            g.append(row)
            index+=1
        def edge(k,left,right):
            a,b=by[left],by[right]
            edges.append(dict(group=group,category=k,family=kind,dtype=dtype,source=a["index"],target=b["index"],
                              sync=a["sync"]*b["sync"],from_y=a["y"],to_y=b["y"],switch=int(a["y"]!=b["y"])))
        return item,edge
    for dtype in DTYPES[:2]:
        make,pair=start("test",dtype,32)
        make("upstream",len(ROWS),sum(ROWS)*BATCH,batch=BATCH,pattern="upstream")
        for b in (1,7,32):
            for length in (16384,65536,262144):
                make,pair=start("long",dtype,32)
                make("even",b,length*b,base=b,length=length,pattern="uniform")
    for d in DTYPES:
        sizes=SIZES if d!="f32" else (1,7,128,2048)
        for b in sizes:
            n=b*4097
            # Typical and concentrated lengths share the same values, including address.
            make,pair=start("threshold",d,32)
            for layout in (("even","last") if 1<b<=128 and d!="f32" else ("even",)):
                for key,delta,extra in (("lo",-2,0),("pre",-1,0),("point",0,0),("hi",1,0),
                                        ("empty",0,1),("placebo",-1,1)):
                    make(layout+"."+key,b+extra,n+delta,base=b,length=4097,delta=delta,add=extra,
                         pattern=layout,sync=b in (1,7,128,2048))
                def link(k,a,c):
                    pair(k,layout+"."+a,layout+"."+c)
                link("earlier","lo","pre")
                link("cross","pre","point")
                link("later","point","hi")
                link("empty","point","empty")
                link("placebo","pre","placebo")
            if 1<b<=128 and d!="f32":
                pair("imbalance","even.point","last.point")
    inputs,_=bags()
    sets=defaultdict(list)
    for q in inputs:
        if q["shape"] in SHAPES and q["policy"] in PATTERNS or q["graph"]:
            sets[q["group"]].append(q)
    for g in sets.values():
        t=g[0]
        for d in (("i32","i64") if t["graph"] else
                  ("i64","f32") if t["shape"]=="main" and t["length"] in (1,8,32,64) else
                  ("i"+str(t["bits"]),)):
            make,pair=start("lists" if t["graph"] else "lengths",d,t["bits"])
            for q in g:
                name=q["policy"]
                make(name,q["bags"],q["used"],base=q["bags"],length=q["length"],
                     pattern=name,source=q["index"],sync=q["graph"]!="" or name in ("constant","q32g1","q32g32"))
            if t["graph"]:
                pair("order","id","sorted")
                pair("order","id","permuted")
            else:
                for gap in (2,8,32):
                    pair("skew","constant",f"q{gap}g1")
                    pair("histogram",f"q{gap}g1",f"q{gap}g32")
    return menu,edges


def schedule(r):
    items=plan()[0]
    Random(seed(r)).shuffle(items)
    return items


def order(g,r,s):
    rng=Random(seed(r)+15601*g[0]["group"]+422153*PHASES.index(s))
    names=[f'{q["index"]}:{a}' for q in g if s in phases(q) for a in arms(q,s)]
    assert len(names)>0
    return [rng.sample(names,len(names)) for _ in range(BLOCKS)]


def sizes(t):
    assert t["origin"]==-1
    if t["family"]=="test":
        return np.asarray(ROWS,dtype=np.int64)
    q=np.zeros(t["segments"],dtype=np.int64)
    b=t["base"]
    if t["policy"]=="last":
        q[b-1]=t["values"]
    else:
        q[:b]=t["length"]
        q[b-1]+=t["delta"]
    assert q.min()>=0 and q.sum()==t["values"]
    return q


def verify(save=False):
    menu,edges=plan()
    grid=[q for g in menu for q in g]
    assert {x["family"] for x in grid}==set(GROUPS)
    for x in edges:
        a,b=grid[x["source"]],grid[x["target"]]
        switch=(x["category"] in ("cross","empty") and a["base"]<=2048 and a["dtype"]!="f32")
        assert x["switch"]==switch
        if a["family"]=="threshold":
            u,v=sizes(a),sizes(b)
            if x["category"] in ("empty","placebo"):
                assert np.array_equal(u,v[:-1]) and v[-1]==0
            elif x["category"]!="imbalance":
                assert np.array_equal(u[:-1],v[:-1]) and v[-1]==u[-1]+1
    for f,items in ((FRAME,grid),(PAIRS,edges)):
        if save:
            assert not f.exists()
            write_csv(f,items)
        assert read(f)==[{k:str(v) for k,v in t.items()} for t in items]
    return grid,edges


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    grid,edges=verify(cli.parse_args().save)
    print(len(grid),"workloads",len(set(t["group"] for t in grid)),"groups",Counter(x["family"] for x in grid))
    print("settings",sum(len(phases(x)) for x in grid),"arms",sum(len(arms(t,s)) for t in grid for s in phases(t)))
    print(len(edges),"pairs",sum(len(phases(x)) for x in edges),"contrasts",Counter((x["category"],x["switch"]) for x in edges))
