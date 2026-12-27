"""Frame and project runner format for llama.cpp TOP_K."""
from collections import Counter
from itertools import product
import re

from .ggml_design import inputs,test_topk
from .topk_build import PR
from .build import HERE
from .stats import write_csv

W=(520,1000,2048,3000,4096)
M=(2,16,32,48,64,128,256,512)
CASES={(n,m,16) for n,m in product(W,M)}
SAMPLER={(151936,1,k) for k in (20,40)}
N=(511,512,513,520,1000,1023,1024,1025,1100,2048,3000,4095,4096,4097)
ROWS=(1,2,16,107,108,109,128,256)
FULL={(n,m,16) for n,m in product(N,ROWS)}
CONTROL=tuple(product((1,2),(1,8,16,40,256,1024)))
SETTINGS=("stock","cap","off")
CONFIG={"stock":(False,False),"cap":(True,False),"off":(True,True),"test":(False,False)}
SELECT=r"ne=\[(?:(?:520|1000|2048|3000|4096),(?:2|16|32|48|64|128|256|512),1,1\],k=16,|151936,1,1,1\],k=(?:20|40),)"
ANCHOR=r"ne=\[151936,1,1,1\],k=40,"


def native_cases(smoke=False):
    regex=ANCHOR if smoke else SELECT
    group=Counter()
    for n,m,y,z,s,k,d in test_topk():
        assert (y,z,s,d)==(1,1,1,"default")
        params=f"type=f32,ne=[{n},{m},1,1],k={k},ties=0"
        if re.search(regex,params):
            group[n,m,k]+=1
    assert sum(group.values())==(1 if smoke else 44)
    assert set(group)==({(151936,1,40)} if smoke else CASES|SAMPLER)
    return group


def sequence(mode,run):
    return ("new","old") if run==1 else ("old","new")


def arms(case):
    return ("old","aa","new","restore")+(("sort",) if case["n"]<=4096 else ())+(
           ("wide",) if 4095<=case["n"]<=4097 else ())


def route(n,m,arm="new",sm=108):
    if arm in ("old","aa"):
        return "bitonic" if n<=1024 else "cub"
    upper=1024 if arm=="restore" else 512
    rows=2147483647 if arm=="sort" else 1
    if n<=upper or rows<m<=sm and n<=1024:
        return "bitonic"
    return "radix" if m>rows or n>(4097 if arm=="wide" else 4096) else "cub"


def grid():
    counts=native_cases()
    seen={}
    for r in inputs(PR):
        assert (r["y"],r["z"],r["stride"],r["dist"])==(1,1,1,"default")
        t=(r["n"],r["m"],r["k"])
        assert t not in seen and r["index"]==len(seen)
        seen[t]=r
    assert len(seen)==204
    for n,m,k in sorted(FULL-seen.keys()):
        seen[n,m,k]=dict(n=n,m=m,k=k,y=1,z=1,stride=1,rows=m,index=len(seen),core=0,dev=0,repo=0)
    for t,p in seen.items():
        row={f:p[f] for f in ("index","n","m","y","z","stride","rows","k","dev","core","repo")}
        if t in counts:
            assert p["repo"]==counts[t]
        routes={a+"_path":route(*t[:2],a) for a in arms(row)}
        yield dict(**row,**routes,original=int(p["index"]<204),added=int(t in CASES),
                   sampler=int(t in SAMPLER),matched=int(t in FULL),native=counts[t],control=0)
    for group,(m,k) in enumerate(CONTROL,1):
        for j,n in enumerate((4095,4096,4097)):
            row=dict(index=len(seen)+(group-1)*3+j,n=n,m=m,y=1,z=1,stride=1,rows=m,
                     k=k,dev=0,core=0,repo=0,original=0,added=0,sampler=0,matched=0,native=0,control=group)
            yield dict(**row,**{a+"_path":route(n,m,a) for a in arms(row)})


if __name__=="__main__":
    cases=list(grid())
    print(len(cases),sum(x["native"] for x in cases))
    write_csv(HERE/"topk_grid.csv",cases)
