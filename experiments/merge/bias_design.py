"""Caller selection before new GPU measurements, plus fixed test and release rules."""
from collections import Counter
from functools import lru_cache
from random import Random

from .build import HERE
from .design import read
from .vision_ops import SOURCE,imagesize,roster

ARMS=("native","old","aa","new","first","rest","narrow","grid","screen","frequent","positive")
LOCAL=("old","aa","new","grid")
PREP={"cold":("evict",1),"eight":("repeat",8)}
DTYPES=("fp32","fp16")
BATCHES=(1,16)
REPS=9
POLICIES=("first","frequent","minimum","maximum","extremes","narrow","uniform")
CACHED=("g09n","g09p")
BLOCKS=21
OP=72225


@lru_cache(maxsize=1)
def inventory():
    return read(SOURCE)


@lru_cache(maxsize=1)
def models():
    ids=tuple(k for k in roster() if any(t["model"]==k and t["op"]=="gather" and int(t["eligible"])
                                         for t in inventory()))
    assert len(ids)==16 and len(roster())==27
    return ids


def shape_key(c):
    return tuple(c[k] for k in ("axis","m","n","k","inner"))


@lru_cache(maxsize=None)
def sites(key):
    rows=[t for t in inventory() if t["model"]==key and t["name"]=="aten.index.Tensor"]
    result=[]
    leaders={}
    for i,t in enumerate(rows):
        assert int(t["ordinal"])==i and t["op"]=="gather" and int(t["eligible"])==1
        assert t["precision"]=="torch.int64" and int(t["z"])>=0 and int(t["w"])<int(t["n"])
        x={k:int(t[k]) for k in ("axis","m","n","k","inner")}
        x.update({k:t[k] for k in ("model","source","shape","index","output")})
        x.update(site=i,group=leaders.setdefault(shape_key(x),i),size=x["m"]*x["k"]*x["inner"])
        result.append(x)
    counts=Counter(x["group"] for x in result)
    return [dict(x,frequency=counts[x["group"]]) for x in result]


def weights(key):
    if key.startswith("g"):
        docs=read(HERE/"family_weights.csv")
        return [v for v in docs if v["model"]==key]
    return [v for v in read(HERE/"flat_resources.csv") if v["id"]==key]


def seed(key,r,kind):
    return 9943991+3111719*int(r)+1009*models().index(key)+91171*int(kind=="full")


def indices(r):
    frame=list(range(3925))
    Random(2414613).shuffle(frame)
    return [frame[j:j+16] for j in (16*(r*REPS+i) for i in range(REPS))]


def sequence(key,r,batch,dtype):
    seq=list(range(REPS))
    Random(seed(key,r,"full")+batch*17497+DTYPES.index(dtype)*711).shuffle(seq)
    return seq


def dtype_order(key,r,kind):
    items=list(DTYPES)
    Random(seed(key,r,kind)).shuffle(items)
    return items


def site_order(key,r,dtype):
    seq=list(range(len(sites(key))))
    Random(seed(key,r,"local")+5099*DTYPES.index(dtype)).shuffle(seq)
    return seq


def batch_order(key,r,dtype):
    seq=list(BATCHES)
    Random(seed(key,r,"full")+3151*DTYPES.index(dtype)).shuffle(seq)
    return seq


def priorities(calls):
    leaders=[q["group"] for q in calls if q["group"]==q["site"]]
    small=sorted(leaders,key=lambda j:(calls[j]["size"],j))
    large=sorted(leaders,key=lambda j:(-calls[j]["size"],j))
    freq=sorted(leaders,key=lambda j:(-calls[j]["frequency"],j))
    narrow=sorted(leaders,key=lambda j:(calls[j]["inner"],j))
    extremes=[]
    while len(extremes)<len(leaders):
        order=small if len(extremes)%2==0 else large
        extremes.append(next(i for i in order if i not in extremes))
    return dict(first=leaders,minimum=small,maximum=large,frequent=freq,narrow=narrow,extremes=extremes)


def assignments(calls,ratios):
    ranks=priorities(calls)
    assert set(ratios)==set(ranks["first"])
    frequent=set(ranks["frequent"][:2])
    out={a:[] for a in ARMS}
    for x in calls:
        j=x["site"]
        parent=x["group"]
        ratio=ratios[parent]
        for a in ("native","new","old","grid"):
            out[a].append(a)
        out["aa"].append("old")
        out["first"].append("new" if not j else "old")
        out["rest"].append("old" if not j else "new")
        out["narrow"].append("old" if x["inner"]<=8 else "new")
        out["screen"].append("old" if ratio>1.20 else "new")
        out["frequent"].append("old" if parent in frequent and ratio>1.20 else "new")
        out["positive"].append("new" if ratio<=1/1.1 else "old")
    return out


def check():
    assert sum(len(sites(k)) for k in models())==264
    assert sum(len(sites(k)) for k in CACHED)==20
    assert all(x["axis"] in (0,1) and x["k"]>0 for k in models() for x in sites(k))
    assert all(weights(k) and imagesize(k)>0 for k in models())
    ids=[i for r in range(4) for bag in indices(r) for i in bag]
    assert len(set(ids))==len(ids)==4*REPS*16


if __name__=="__main__":
    check()
    print("models",models(),"groups",sum(len(priorities(sites(k))["first"]) for k in models()))
