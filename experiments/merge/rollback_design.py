"""Tile follow-up, conditioned on the measured PR and its actual fix."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from math import prod
from random import Random
import json

from .build import HERE
from .ort_design import tile,grid as initial,public,state
from .rollback_build import PR,TESTS,read
from .stats import write_csv

GRID=HERE/"rollback_grid.csv"
ARMS=("old","aa","new","fix","from_input","from_output")
PHASES=("direct","graph")
OUTPUT=2**18


def repository():
    tests=defaultdict(Counter)
    for x in read(TESTS):
        if x["selection"]=="measure":
            tests[x["stage"]][tuple(json.loads(x["shape"])),tuple(json.loads(x["repeat"]))]+=1
    assert tests["new"]==tests["pre_fix"] and tests["old"]<tests["new"]<tests["fix"]
    return tests


def enlarged(s,r):
    # One common expansion can be assigned to the input (offline) or to
    # repetitions (during the kernel). Both produce bit-identical outputs.
    index=max(i for i,v in enumerate(r) if v!=1)
    z=prod(s)*prod(r)
    factor=(OUTPUT+z-1)//z
    assert factor>1
    a,b=list(s),list(r)
    a[index]*=factor
    b[index]*=factor
    return (s,tuple(b)),(tuple(a),r)


def geometry(x):
    branch=x["stratum"]
    if branch=="general":
        return {"vector":0,"blocks":0,"selected":"general"}
    w=x["width"]
    v=next(k for k in (4,2,1) if w%k==x["offset"]%k==0)
    n=prod(x["shape"])//v
    blocks=(n+255)//256
    return dict(vector=v,blocks=blocks,selected="output" if blocks<128 else "input")


def split(n,b,repeats):
    assert n%b==0
    return (b,n//b),((repeats,1) if b==1 else (1,repeats))


def grid():
    tests=repository()
    cases=[]
    def put(src,x,r,offset=0,*,pair=-1,member="",shared=False,prior=0,original=-1,core=0,pub=0):
        index=len(cases)
        q=tile(x,r,offset)
        key=(x,r)
        source=pair+10000 if shared else index
        cases.append(dict(index=index,source_id=source,src=src,pair=pair,member=member,
                          original=original,core=core,public=pub,prior=prior,
                          old_test=tests["old"][key],new_test=tests["new"][key],fix_test=tests["fix"][key],
                          size=prod(q["out"]),**geometry(q),**q))

    for t in initial(PR):
        put("main",t["shape"],t["extra"][0],t["offset"],original=t["index"],core=t["core"],pub=t["public"])
    for pr in (6376,6561,9648):
        t=public()[pr][0]
        put("history",t["shape"],t["extra"][0],prior=pr)
    for j,(x,r) in enumerate(tests["fix"]):
        put("tests",x,r)
        if (x,r) in tests["new"]:
            for name,spec in zip(("repeats","input"),enlarged(x,r)):
                put("scale",*spec,pair=j,member=name,shared=True)
    # Match the physical launch transition exactly at the first vector
    # on either side. For 64 rows, increment each row by one vector.
    counter=100
    for b in (1,64):
        for v,offset in ((4,0),(2,2),(1,1)):
            for factor in (2,8,128):
                for change in (0,1):
                    n=(127*256+change*b)*v
                    put("edge",*split(n,b,factor),offset,pair=counter,member="upper" if change else "lower")
                    assert cases[-1]["blocks"]==127+change and cases[-1]["vector"]==v
                counter+=1
    for b in (1,64):
        for n in (32768,65536,131072):
            for offset in (0,1,2):
                put("align",*split(n,b,32),offset,pair=counter,member=str(offset),shared=True)
            counter+=1
    # Deduplication is within a source frame. A repeated shape in another
    # frame has an independent observation and is never pooled for prevalence.
    return cases


def seed(run):
    return 1118711053+run*184781


def schedule(run):
    rows=grid()
    Random(seed(run)).shuffle(rows)
    return rows


def records():
    return [state(x) for x in grid()]


def verify(write=False):
    rows=records()
    if write:
        write_csv(GRID,rows)
    assert read(GRID)==[{k:str(v) for k,v in x.items()} for x in rows]
    assert Counter(x["src"] for x in rows)==dict(main=60,history=3,tests=17,scale=22,align=18,edge=36)
    return len(rows)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    print("Fix and controls",verify(p.parse_args().record))
