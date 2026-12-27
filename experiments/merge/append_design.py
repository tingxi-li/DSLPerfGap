"""Inputs for two independently selected page-cache changes."""
import json
import re

from .build import HERE
from .stats import write_csv


MODELS = {"l1b":(8,64,16), "l3b":(8,128,28), "l8b":(8,128,32), "l70b-tp8":(1,128,80)}
LENGTHS = {"decode":[1]*8,"mixed":[4993]+[1]*7,"single":[5000],"even":[625]*8}
STACK = ("decode","even","short","cache")
GRID = [
    ("l1b","short",[8]*8,0,16), ("l1b","single1",[1],127,16),
    ("l1b","cache",[1]*128,127,16), ("l8b","cache",[1]*128,127,16),
    ("l8b","size107",[1]*107,127,16), ("l8b","size108",[1]*108,127,16),
    ("l8b","size109",[1]*109,127,16), ("l8b","short",[8]*8,0,16),
    ("l8b","prefill",[128],0,16), ("l8b","tail",[121]+[1]*7,0,16),
    ("l8b","narrow",[16]*8,0,16), ("l8b","small",[1]*8,127,16),
    ("l8b","page",[1]*128,127,64), ("l8b","many",[1]*512,127,16),
    ("l70b-tp8","cache",[1]*128,127,16), ("l70b-tp8","short",[8]*8,0,16),
    ("l3b","cache",[1]*128,127,16), ("l3b","short",[8]*8,0,16),
]
MLA = [(1,1,64), (8,1,64), (63,1,64), (64,1,64), (65,1,64),
       (107,1,64), (108,1,64), (109,1,64), (1024,1,64), (4096,1,64),
       (16384,1,16), (16384,128,64), (16384,16384,64), (4096,4096,64)]


def labelled(pr, i, public, model, name, q, prefix, page, depth=1):
    h,d,l=MODELS.get(model,(1,512,1))
    return dict(pr=pr,index=i,public=public,model=model,name=name,append=q,prefix=prefix,
                nnz=sum(q),bs=len(q),page=page,heads=h,width=d,layers=l,depth=depth)


def generate(pr):
    if pr==588:
        cases=[(model,name,q,0,16) for model in MODELS for name,q in LENGTHS.items()]
        for i,values in enumerate(cases+GRID):
            yield labelled(pr,i,int(i<len(cases)),*values)
        extra=labelled(588,16+len(GRID),0,"test","remaining",[45,8,25,22],0,16)
        yield dict(extra,heads=32,width=128)
    else:
        assert pr==3524
        for i,(n,b,page) in enumerate([(n,1,64) for n in (16384,32768,65536)]+MLA):
            assert n%b==0
            yield labelled(pr,i,int(i<3),"mla",f"{n}t{b}b{page}p",[n//b]*b,0,page)


def stack():
    for row in generate(588):
        if row["name"] in STACK:
            yield dict(row,depth=row["layers"])


def recorded(source):
    """Read just the reported numerical fields. No PR body is required at replay."""
    import ast
    pairs={}
    for pr in ("583","588"):
        body=source[pr]["body"]
        rows=re.findall(r"model:\s*(\S+)\s+seqlens:\s*(\[.*?\])\s+single_layer:\s*([\d.]+)ms\s+all_layers:\s*([\d.]+)ms",body)
        assert len(rows)==16
        for r,(name,length,t,s) in zip(generate(588),rows):
            i=r["index"]
            assert r["model"]==name and r["append"]==ast.literal_eval(length)
            entry=pairs.setdefault(i,dict(pr=588,index=i,model=name,name=r["name"],nnz=r["nnz"]))
            k="before" if pr=="583" else "after"
            entry[k+"_us"]=round(1000*float(t),4)
            entry[k+"_stack_us"]=round(1000*float(s),4)
    for i,(n,a,b) in enumerate(((16384,15.7,8.8),(32768,49.1,27.2),(65536,93.,49.8))):
        pairs[16+i]=dict(pr=3524,index=i,model="mla",name=f"{n}t1b64p",nnz=n,before_us=a,after_us=b)
    return list(pairs.values())


if __name__=="__main__":
    import sys
    with open(sys.argv[1]) as f:
        write_csv(HERE/"append_public.csv",recorded(json.load(f)))
