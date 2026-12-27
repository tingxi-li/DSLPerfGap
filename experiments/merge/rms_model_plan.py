"""Two checkpoints with RMSNorm using epsilon 1e-5 and width 2048."""
from collections import Counter
from random import Random
from .warper_design import VOCAB

MODELS={"tiny":45,"smol17":49}
WIDTH=2048
CASES=((1,63,0),(1,64,0),(1,65,0),(1,512,0),(2,512,0),
       (1,512,511),(2,512,511),(16,512,511))
PHASES=("one","sequence","model")
ARMS=("old","aa","first","new","old1","aa1","first1","new1","four","split")
SHIFT=("old1","aa1","first1","new1")
COMPARISONS={"all":("new","old","aa"),"first":("first","old","aa"),
             "shift_all":("new1","old1","aa1"),"shift_first":("first1","old1","aa1"),
             "four":("four","old","aa"),"split":("split","old","aa"),
             "parent_layout":("old1","old","aa")}


def seed(key,r):
    return 51792380+int(key=="tiny")*10909+r*8527


def plan(key,r):
    cases=[]
    for i,(b,n,p) in enumerate(CASES):
        m=b*(n-p)
        cases.append(dict(model=key,index=i,context="decode" if p else "prefill",batch=b,prompt=n,prefix=p,
                          rows=m,width=WIDTH,vocab=VOCAB[key],sites=MODELS[key],native="v8" if m<=64 else "v4"))
    Random(seed(key,r)+43).shuffle(cases)
    return cases


def use_parent(arm,i):
    return arm in ("old","aa","old1","aa1") or (arm in ("first","first1") and i>0)


def active(t,arm,i):
    assert 0<=i<t["sites"] and arm in ARMS
    if use_parent(arm,i):
        return "old"
    if arm in SHIFT or arm=="split":
        return "split"
    return "v4" if arm=="four" else t["native"]


def expected(t,arm,phase):
    count=1 if phase=="one" else t["sites"]
    return Counter(active(t,arm,i) for i in range(count))


def names(phase):
    return ("old","aa","new","old1","aa1","new1","four","split") if phase=="one" else ARMS


def endpoint(t,phase):
    return {k:v for k,v in COMPARISONS.items() if v[0] in names(phase)}


def gate(scores):
    return scores["finite"] and scores["rel"]<=.005 and scores["top1"]
