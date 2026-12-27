"""Predeclared masks and matched Softmax inputs for the Swin follow-up."""
from random import Random
from .build import HERE
from .design import read
from .stats import write_csv
from .vtrace_design import select
from .vision_ops import pretrained

MODELS=("swint","swins","swin","swin2t","g06p","g06n","g07p","g07n")
CHANGES=(30217,31821,38602,4058)
FULL=CHANGES[:2]
TYPES=("f16","f32")
LEVELS=(0,64,100,160)
WIDE=(0,32,56,64,72,76,80,82,84,86,87,88,89,90,92,94,96,98,100,102,104,108,112,120,128,160,256)
PHASES={"cold":"evict","repeat":"repeat"}
ARMS=("old","aa","new")
DEPLOY=("old","aa","shift","plain","new")
REPS=9
MENU=HERE/"shift_sites.csv"


def seed(model,r,scope):
    return 8513621+1576917*r+10051*MODELS.index(model)+72817*int(scope)


def images(r,scope):
    positions=list(range(3925))
    Random(2414613).shuffle(positions)
    assert 0<=r<=3
    start=1280+32*r
    return positions[start+1:start+REPS+1] if scope else positions[start:start+1]


def menu(model):
    assert model in MODELS
    return [t for t in select(model,1) if t["op"]=="softmax"]


def identify(net,t):
    name=t["source"].removesuffix(".attn.softmax")
    assert name+".attn.softmax"==t["source"]
    block=net.get_submodule(name)
    assert not block.dynamic_mask
    return block


def census(model,net):
    import torch
    records=[]
    for t in menu(model):
        block=identify(net,t)
        mask=block.attn_mask
        h=int(block.attn.num_heads)
        row=dict(site=t["site"],model=model,source=t["source"],m=t["m"],n=t["n"],heads=h,
                 role="none",native=0,partner=-1,excluded=0)
        if mask is not None:
            assert bool(((mask==-100)|(mask==0)).all()) and bool((mask==0).any(dim=2).all())
            assert tuple(mask.shape)==(t["m"]//(h*t["n"]),t["n"],t["n"])
            count=int((mask==-100).sum())*h
            assert 0<count<t["m"]*t["n"]
            a=records[-1]
            assert a["role"]=="none" and a["source"].split(".")[1]==row["source"].split(".")[1]
            assert all(a[k]==row[k] for k in ("m","n","heads"))
            row.update(role="shift",native=100,partner=a["site"],excluded=count)
            a.update(role="borrow",partner=row["site"],excluded=count)
        records.append(row)
    return records


def sites(model=None):
    records=[]
    for t in read(MENU):
        row={k:(v if k in ("model","source","role") else int(v)) for k,v in t.items()}
        if model is None or t["model"]==model:
            records.append(row)
    return records


def levels(site,pr):
    if site["role"]=="none":
        return (0,)
    if site["site"]==454 and pr in FULL:
        return WIDE
    return LEVELS


def assignments(site,arm):
    if arm=="aa":
        return "aa"
    if arm in ("new","old"):
        return arm
    assert arm in ("shift","plain")
    return "new" if (arm=="shift")==(site["role"]=="shift") else "old"


def generate():
    rows=[]
    for m in MODELS:
        net=pretrained(m)
        rows.extend(census(m,net))
        del net
    assert len(rows)==144 and sum(v["role"]=="shift" for v in rows)==49
    write_csv(MENU,rows)
    assert sites()==rows


if __name__=="__main__":
    generate()
