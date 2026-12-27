"""Frozen same-pool orderings and public-first runs for the model call argument experiment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from random import Random

from .caller_menu import PRS,menu,construct,HERE,FRAME,write,read,SIZES
from .neighbors_design import axes,key,launch_seed,input_seed,edited
from .neighbors_budget_design import alternate,prioritize,size
from .author_order_design import slot as previous_slot, arms, ROUNDS

RANKS=HERE/"caller_ranks.csv"
PLAN=HERE/"caller_plan.csv"
PAIRS=HERE/"caller_boundaries.csv"
SCREEN=("uniform","extremes","boundary","path","caller")
ALL=(*SCREEN,"minimum","maximum")
SWEEP="sweep"
RULES=(SWEEP,*SCREEN)


def boundary_pairs(tasks):
    """Power of two versus a larger value. Require a single independent axis to change."""
    axes_by_id={i:axes(q) for i,q in tasks.items()}
    rows=[]
    for a,b in combinations(tasks,2):
        x,y=axes_by_id[a],axes_by_id[b]
        if x.keys()!=y.keys():
            continue
        edits=[k for k,v in x.items() if y[k]!=v]
        if len(edits)!=1:
            continue
        k,=edits
        left,right=(a,b) if x[k]<y[k] else (b,a)
        lo,hi=axes_by_id[left][k],axes_by_id[right][k]
        if lo<2 or lo&(lo-1) or hi>=2*lo:
            continue
        # Check all other operator arguments, including layout, flags and type.
        t=edited(tasks[left],k,hi)
        if key(t)!=key(tasks[right]):
            continue
        rows.append(dict(pr=t["pr"],left=left,right=right,axis=k,lo=lo,hi=hi))
    return sorted(rows,key=lambda x:(Fraction(x["hi"],x["lo"]),x["left"],x["right"]))


def coverage(tasks,calls):
    """Equal weight per planned deployment. Keep the site share only for tie-breaking."""
    share=defaultdict(Fraction)
    where=defaultdict(set)
    for t in calls:
        if not t["active"]:
            continue
        i=t["index"]
        where[i].add((t["model"],t["setting"]))
        share[i]+=Fraction(1,t["sites"])
    assert set(where)==set(tasks)
    used=set()
    todo=set(tasks)
    sequence=[]
    while todo:
        choice=min(todo,key=lambda i:(-len(where[i]-used),-share[i],i))
        sequence.append(choice)
        used.update(where[choice])
        todo.remove(choice)
    return sequence,share


def choices(p,r):
    values=sorted(menu(p)[0])
    Random(219100301+1000*p+r).shuffle(values)
    return values


@lru_cache(maxsize=None)
def rankings(p):
    tasks,g,calls=menu(p)
    assert all(t["public"]=="" for t in g)
    low=sorted(tasks,key=lambda i:(size(tasks[i]),i))
    ext=list(alternate(low))
    pub,_,table=construct(p)
    seen={pub[g["index"]]["stratum"] for g in table if g["overlap"]=="public"}
    paths=[]
    for i in ext:
        tag=tasks[i]["stratum"]
        if tag not in seen:
            paths.append(i)
            seen.add(tag)
    pairs=boundary_pairs(tasks)
    boundary=prioritize((q[k] for q in pairs for k in ("left","right")),ext)
    caller,share=coverage(tasks,calls)
    ranks=dict(uniform=choices(p,0),extremes=ext,boundary=boundary,path=prioritize(paths,ext),
               caller=caller,minimum=low,maximum=low[::-1])
    assert tuple(ranks)==ALL and all(sorted(x)==sorted(tasks) for x in ranks.values())
    return ranks,pairs,share,len(paths)


def slot(r,rule):
    if rule==SWEEP:
        assert r in (*ROUNDS,3)
        return 30+r
    assert rule in SCREEN
    return previous_slot(r)


def arm_seed(p,r,rule,i):
    if rule==SWEEP:
        return arms(p,r,i)+18_501_791_011
    return arms(p,r,i)


def jobs(r,sweep):
    assert r in ROUNDS or (sweep and r==3)
    order=list(product(PRS,(SWEEP,) if sweep else SCREEN))
    Random(981407109+100*r+int(sweep)).shuffle(order)
    return order


@lru_cache(maxsize=None)
def task(p,r,rule):
    t=slot(r,rule)
    tasks=menu(p)[0]
    if rule==SWEEP:
        a=sorted(tasks)
        Random(launch_seed(p,t)).shuffle(a)
        return tuple(tasks[j] for j in a)
    pub,_,grid=construct(p)
    ids=[q["index"] for q in grid if q["overlap"]=="public"]
    Random(launch_seed(p,t)).shuffle(ids)
    order=choices(p,r) if rule=="uniform" else rankings(p)[0][rule]
    return tuple([pub[i] for i in ids]+[tasks[i] for i in order[:2]])


def tables():
    grid,pairs,plan=[],[],[]
    for p in PRS:
        ranks,edges,share,npaths=rankings(p)
        pairs.extend(edges)
        for i in menu(p)[0]:
            grid.append(dict(pr=p,index=i,settings=SIZES[p],fraction=str(share[i]),pairs=len(edges),
                             unseen=npaths,**{k:t.index(i)+1 for k,t in ranks.items()}))
    for sweep in (True,False):
        for r in ((*ROUNDS,3) if sweep else ROUNDS):
            for j,(p,rule) in enumerate(jobs(r,sweep)):
                q=task(p,r,rule)
                t=slot(r,rule)
                plan.append(dict(pr=p,frame=FRAME[p],run=r,rule=rule,order=j,seed=launch_seed(p,t),
                                 draw=input_seed(p,t),count=len(q),public=0 if sweep else len(q)-2,
                                 indices=" ".join(str(a["index"]) for a in q)))
    return grid,pairs,plan


def verify(save=False):
    grid,pairs,plan=tables()
    assert len(plan)==17*(4+3*len(SCREEN))
    for f,x in zip((RANKS,PAIRS,PLAN),(grid,pairs,plan),strict=True):
        if save:
            assert not f.exists()
            write(f,x)
        assert read(f)==[{k:str(v) for k,v in t.items()} for t in x]
    return plan


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--save",action="store_true")
    a=parser.parse_args()
    verify(a.save)
    g,b,jobs_=tables()
    print(len(g),len(b),Counter(x["pr"] for x in b),len(jobs_))
