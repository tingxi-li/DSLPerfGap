"""A classifier workload menu defined from forward sites, independent of new timings."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from random import Random

from .build import HERE
from .design import read,rank_grid
from .framework_design import ATTEMPT,POLICIES,features
from .framework_public import F,H,S,anchors
from .stats import write_csv
from .vision_ops import SOURCE,roster

GRID=HERE/"vtrace_sites.csv"
OPS=("layer","softmax")
CHANGES={op:tuple(p for p,v in ATTEMPT.items() if v==op) for op in OPS}
TYPES=(H,F)
BATCHES=(1,16)
PHASES={"cold":"evict","repeat":"repeat"}
BUDGETS=(1,2,4,8)
STRATEGIES=("first","frequent","models",*POLICIES,"uniform")


@lru_cache(maxsize=1)
def sites():
    records=[]
    first={}
    owners={}
    obs=read(SOURCE)
    for model in roster():
        for line,r in enumerate(obs):
            if r["op"] not in OPS or r["model"]!=model or r["eligible"]!="1":
                continue
            op=r["op"]
            assert int(r["inner"] or 1)==1 and (op!="layer" or r["eps"]=="1e-05")
            m,n=int(r["m"]),int(r["n"])
            form=op,m,n
            i=len(records)
            lead=first.setdefault(form,i)
            key=owners.setdefault((model,form),i)
            records.append(dict(site=i,line=line,model=model,op=op,m=m,n=n,
                               source=r["source"],ordinal=int(r["ordinal"]),name=r["name"],
                               shape=r["shape"],first=lead,example=int(i==lead),local=key))
    counts=Counter(t["first"] for t in records)
    breadth=Counter(t["first"] for t in records if t["local"]==t["site"])
    return tuple(dict(**t,frequency=counts[t["first"]],models=breadth[t["first"]]) for t in records)


def select(key,batch):
    return [v for v in sites() if v["model"]==key and (batch==1 or v["example"])]


def models():
    return tuple(k for k in roster() if select(k,1))


def menus(op):
    return [t for t in sites() if t["op"]==op and t["example"]]


def seed(key,r):
    return 5138714+r*2006379+1013*models().index(key)


def indices(r):
    # Different images from the classifier Gather panel in the same corpus.
    frame=list(range(3925))
    Random(2414613).shuffle(frame)
    start=1024+r*16
    return frame[start:start+16]


def settings(key,r):
    jobs=[(dt,b) for dt,b in product(TYPES,BATCHES) if select(key,b)]
    Random(seed(key,r)+4811).shuffle(jobs)
    return jobs


def sequence(key,r,dt,batch):
    order=select(key,batch)
    rand=Random(seed(key,r)+61478*batch+321*(dt==F))
    rand.shuffle(order)
    seq=[]
    for site in order:
        tests=list(CHANGES[site["op"]])
        rand.shuffle(tests)
        seq.append((site,tests))
    return seq


def synthetic(site,r,dt,batch):
    return 30591102+9164721*r+site["site"]*157+1017*batch+17*(dt==F)


def config(site,p,dt,batch):
    assert p in CHANGES[site["op"]]
    return dict(pr=p,op=site["op"],**asdict(S(site["m"]*batch,site["n"],dt)))


def priorities(pr,dt):
    def row(shape,i):
        size,width,stratum=features(pr,shape)
        return dict(index=i,rows=1,span=size,width=width,stratum=stratum)
    menu=menus(ATTEMPT[pr])
    held=[row(S(t["m"],t["n"],dt),t["site"]) for t in menu]
    rank_grid([row(anchors()[pr],-1),*held])
    out={k:[q["index"] for q in sorted(held,key=lambda x:x[k])] for k in POLICIES}
    out["first"]=[t["site"] for t in menu]
    for policy,field in (("frequent","frequency"),("models","models")):
        out[policy]=[t["site"] for t in sorted(menu,key=lambda x:(-x[field],x["site"]))]
    return out


def check(write=False):
    grid=list(sites())
    assert len(roster())==27 and len(models())==18
    assert Counter(t["op"] for t in grid)=={"softmax":227,"layer":464}
    assert [len(menus(op)) for op in OPS]==[40,33]
    assert len(set(sum((indices(r) for r in range(4)),[])))==64
    assert len({(t["model"],t["name"],t["ordinal"]) for t in grid})==len(grid)
    assert sum(map(len,CHANGES.values()))==17
    for op in OPS:
        for p,t in product(CHANGES[op],TYPES):
            a=priorities(p,t)
            assert set(a)==set(STRATEGIES)-{"uniform"}
            assert all(sorted(t)==a["first"] for t in a.values())
    if write:
        assert not GRID.exists()
        write_csv(GRID,grid)
    assert read(GRID)==[{k:str(v) for k,v in x.items()} for x in grid]
    return grid


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    grid=check(args.write)
    print(len(grid),len(models()),CHANGES)
    for b in BATCHES:
        print("batch",b,"eligible real, paired control",*[sum(len(tests)*int(bool(not kind or t["example"]))
            for k in models() for dt in TYPES for t,tests in sequence(k,1,dt,b)) for kind in (0,1)])
