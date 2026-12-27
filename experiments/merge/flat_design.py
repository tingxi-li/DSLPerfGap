"""K2b. Six real networks, four address interventions and actual replacement subsets."""
from functools import lru_cache
from random import Random

from .design import read
from .flat_assets import MODELS,NETS,SITES,REPS,BATCHES,PIXELS

CHANGE=107287
DTYPES=("fp32","fp16")
LAYOUTS=("native","packed","restored","isolated")
COMMON=("old","aa","new","stock")
SITE=("old","aa","new")
SCOPE=("first","half")
COPY=16
LOCAL_BLOCKS=31
FULL_BLOCKS=21
HOST_BLOCKS=11
TOL={"fp32":(1e-3,1e-3),"fp16":(.03,.03)}


@lru_cache(maxsize=None)
def info(key):
    model,=[x for x in read(NETS) if x["model"]==key]
    assert int(model["pixels"])==PIXELS[key]
    return model


@lru_cache(maxsize=None)
def all_sites(key):
    site=[q for q in read(SITES) if q["model"]==key]
    assert len(site)==int(info(key)["sites"])
    assert sum(int(x["exposed"]) for x in site)==int(info(key)["exposed"])
    assert all(int(x["ordinal"])==k and int(x["width"])%4==0 for k,x in enumerate(site))
    return {r["name"]:r for r in site}


def layouts(key):
    return LAYOUTS if int(info(key)["exposed"]) else LAYOUTS[:2]


def packed(layout):
    return layout in ("packed","isolated")


def take_flat(layout,is_trigger):
    assert layout in LAYOUTS
    return layout=="packed" or (layout=="restored" and not is_trigger) or (
        layout=="isolated" and is_trigger)


def exposed(key,label,layout):
    return packed(layout) and bool(int(all_sites(key)[label]["exposed"]))


def arms(key,layout):
    assert layout in layouts(key)
    flags=("offset","aligned") if layout=="packed" and int(info(key)["exposed"]) else ()
    return (*COMMON,*SCOPE,*flags) if layout in ("native","packed") else COMMON


def assignment(key,actual,layout,arm):
    assert len(actual)==len(all_sites(key)) and set(actual)==set(all_sites(key))
    assert arm in arms(key,layout)
    bad={s for s in actual if exposed(key,s,layout)}
    if arm=="stock":
        return {s:"stock" for s in actual}
    chosen={"first":actual[:1],"half":actual[:len(actual)//2],"new":actual,
            "offset":bad,"aligned":set(actual)-bad,"old":(),"aa":()}[arm]
    return {s:("new" if s in chosen else "old") for s in actual}


def eager(dtype,layout):
    return dtype=="fp32" and layout in ("native","packed")


def seed(model,r):
    return 49317+MODELS.index(model)*157+8011*r


def order(model,r):
    cases=[(dtype,b,layout) for dtype in DTYPES for b in BATCHES for layout in layouts(model)]
    Random(seed(model,r)).shuffle(cases)
    return cases


def requests(model,r,k):
    items=list(range(REPS))
    Random(seed(model,r)+1181*(k+1)).shuffle(items)
    return items


def paths(key,layer,layout):
    return "two" if exposed(key,layer,layout) else "vector"


def signature(layer):
    return (tuple(layer["shape"]),tuple(layer["stride"]),layer["xmod"],layer["wmod"],
            layer["bmod"],layer["eps"])


def validate_sequence(plan,key,layout,trace):
    old=trace["old"]
    assert trace["aa"]==old
    result={}
    for arm,row in trace.items():
        chosen=plan["alternatives"][arm]
        affected=sum(exposed(key,plan["sites"][i]["name"],layout) for i in chosen)
        if arm!="stock":
            assert row["vector"]==old["vector"]-affected
            assert row["moments"]==old["moments"]+affected and row["affine"]==old["affine"]+affected
            assert row["nodes"]==old["nodes"]+affected
        result[arm]=dict(affected=affected,rest_identical=old["other"]==row["other"])
    return result
