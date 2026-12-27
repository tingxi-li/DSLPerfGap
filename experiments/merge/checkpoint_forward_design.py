"""Select all changes of predicate at every affine site, without performance labels."""
from functools import lru_cache
from itertools import product
from random import Random

from .build import HERE
from .checkpoint_layout import RECORD,FILES
from .checkpoint_report import observed,compare
from .design import read
from .flat_assets import REPS
from .graph_report import by

LAYOUTS=("reg","payload")
METHODS=("old","aa","new","select")
ARMS=tuple(a+"_"+b for a,b in product(LAYOUTS,METHODS))
PAIRS=(("old","aa"),("old","new"),("old","select"),("new","select"))
BLOCKS=21
BATCH=1


@lru_cache(maxsize=1)
def frame():
    q={}
    for key,sites in by(list(observed()),("model",)).items():
        t=compare(sites,"payload")
        if t["all_flip"]:
            assert all(v["panel"]=="family" for v in sites)
            q[key[0]]=dict(calls=len(sites),reg=t["registration"],payload=t["exposed"])
    assert len(q)==5 and all(t["reg"]!=t["payload"] for t in q.values())
    return q


@lru_cache(maxsize=None)
def coordinate(model):
    assert model in frame()
    f,=[v for v in read(FILES) if v["model"]==model]
    z={}
    for v in read(RECORD):
        if v["model"]!=model:
            continue
        assert v["status"]=="mapped" and v["payload"] in ("0","4","8","12")
        n=v["name"]+"."+v["param"]
        assert n==v["raw"] and n not in z
        z[n]=dict(start=int(v["start"]),end=int(v["end"]),width=int(v["width"]),
                  reg=int(v["packed"])//4,payload=int(v["payload"])//4)
    assert len(z)==2*frame()[model]["calls"]
    return dict(size=int(f["size"]),header=int(f["header"]),sha=f["sha"],vectors=z)


def seed(r):
    return 74086367+r*23537


def models(r):
    z=sorted(frame())
    Random(seed(r)+72).shuffle(z)
    return z


def ordering(k,r):
    x=list(range(REPS))
    Random(seed(r)+81039*(1+sorted(frame()).index(k))).shuffle(x)
    return x


def select(arm,offset):
    assert arm in ARMS
    return "new" if arm.endswith("_new") or arm.endswith("_select") and not offset else "old"


def layout(arm):
    return arm.split("_")[0]


def verify_plans(model,plans,nodes):
    assert set(nodes)==set(ARMS) and set(plans)==set(LAYOUTS)
    vec=coordinate(model)["vectors"]
    names={n.rsplit(".",1)[0] for n in vec}
    assert len(names)==frame()[model]["calls"]
    for m,calls in plans.items():
        assert {u["name"] for u in calls}==names and len(calls)==len(names)
        for t in calls:
            assert t["shape"][-1]==vec[t["name"]+".weight"]["width"]
            assert t["postmod"]==(t["mod"] if t["contiguous"] else 0)
            assert t["wmod"]==vec[t["name"]+".weight"][m]
            assert t["bmod"]==vec[t["name"]+".bias"][m]
        assert sum(bool(t["wmod"] or t["bmod"]) for t in calls)==frame()[model][m]
    for left,right in zip(*(plans[m] for m in LAYOUTS),strict=True):
        assert all(left[k]==right[k] for k in ("name","shape","stride","mod","postmod"))
        assert bool(left["wmod"] or left["bmod"])!=bool(right["wmod"] or right["bmod"])
    out={}
    for arm,n in nodes.items():
        l=layout(arm)
        base=nodes[l+"_old"]
        if arm.endswith("_aa"):
            assert n==base
        count=0
        shifted=0
        for u in plans[l]:
            s=bool(u["wmod"] or u["bmod"])
            new=select(arm,s)=="new"
            count+=new
            shifted+=int(s and new and not u["postmod"])
        assert n["vector"]==base["vector"]-shifted
        assert n["affine"]==base["affine"]+shifted
        assert n["moments"]==base["moments"]+shifted
        assert n["nodes"]==base["nodes"]+shifted
        out[arm]=dict(changed=shifted,new=count,other_same=n["other"]==base["other"],
                      native_other=n["other"]==nodes["reg_old"]["other"])
    return out
