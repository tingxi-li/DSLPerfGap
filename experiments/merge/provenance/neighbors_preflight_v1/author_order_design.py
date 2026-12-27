"""Immutable sequence of the real two-test supplement experiment."""
from argparse import ArgumentParser
from functools import lru_cache
from random import Random

from .neighbors_design import (HERE, FRAME, read, write, input_seed, launch_seed, construct)
from .neighbors_budget_design import POLICIES, schedules

RELEASE=HERE/"author_order_plan.csv"
RULES=(*POLICIES,"uniform")
ROUNDS=tuple(range(3))


def slot(r):
    assert r in ROUNDS
    return r+4


def arms(p,r,index):
    return 500116611778+500000*p+10000*r+index


def jobs(r):
    assert r in ROUNDS
    seq=[(p,rule) for p in FRAME for rule in RULES]
    Random(824546971+r).shuffle(seq)
    return seq


@lru_cache(maxsize=None)
def task(p,r,rule):
    assert p in FRAME and rule in RULES
    t=slot(r)
    _,orders,_=schedules(p)
    cases,_,grid=construct(p)
    pub=[x["index"] for x in grid if x["overlap"]=="public"]
    Random(launch_seed(p,t)).shuffle(pub)
    if rule=="uniform":
        choices=sorted(orders["extremes"])
        Random(97200491+1000*p+r).shuffle(choices)
    else:
        choices=orders[rule]
    plan=pub+choices[:2]
    assert len(set(plan))==len(pub)+2 and min(choices)>=len(pub)
    return tuple(cases[i] for i in plan)


def table():
    for r in ROUNDS:
        for pos,(p,rule) in enumerate(jobs(r)):
            plan=task(p,r,rule)
            ids=[q["index"] for q in plan]
            yield dict(round=r,order=pos,pr=p,rule=rule,frame=FRAME[p],seed=launch_seed(p,slot(r)),
                       draw=input_seed(p,slot(r)),suite=" ".join(map(str,ids[:-2])),count=len(ids)-2,
                       first=ids[-2],second=ids[-1])


def verify(save=False):
    data=list(table())
    assert len(data)==408 and sum(t["count"] for t in data)==4104
    if save:
        assert not RELEASE.exists()
        write(RELEASE,data)
    assert read(RELEASE)==[{k:str(v) for k,v in t.items()} for t in data]
    return data


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--freeze",action="store_true")
    args=p.parse_args()
    data=verify(args.freeze)
    print("Public-first runs",len(data),"inputs",sum(t["count"]+2 for t in data))
