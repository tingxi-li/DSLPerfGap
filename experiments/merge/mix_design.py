"""Four resident sets per process, with rotations balanced over the eight positions."""
from collections import Counter
from random import Random

from .build import HERE
from .design import read

MODELS=("resnet","tiny","qwen")
PR={"resnet":1112,"tiny":16828,"qwen":2752}
AXIS={"resnet":"batch","tiny":"chunk","qwen":"p"}
VALUES={"resnet":(1,16),"tiny":(2,1),"qwen":(.8,1.)}
TAGS={"resnet":dict(study="sites",op="gn",size="224"),"tiny":dict(study="kv_history",length="2048"),
      "qwen":dict(study="air_model",batch="16")}
B=8
SETS=4
SHAPES=[(k,order) for k in range(B+1) for order in
        (("spread","group") if 2<=k<=B-2 else ("spread",))]
ARMS=("old","aa","new","route")
DATA=HERE/"mix_inputs.csv"
PRED=HERE/"mix_forecasts.csv"


def seed(model,r):
    return 903211+7411*MODELS.index(model)+421*r


def permutation(gen,items):
    z=list(items)
    gen.shuffle(z)
    return z


def order(model,r):
    return permutation(Random(seed(model,r)+1),range(SETS))


def pattern(k,style):
    """Binary sequence. One means the stratum that was slower in prior measurements."""
    assert (k,style) in SHAPES
    if style=="group":
        return [int(i<k) for i in range(B)]
    return [((i+1)*k)//B-(i*k)//B for i in range(B)]


def trace(slots,shift,k,style):
    # Same inputs and endpoint assignments for both orders and all policies.
    assert sorted(slots)==list(range(B)) and shift in range(B)
    rotated=slots[shift:]+slots[:shift]
    schedules=iter(rotated[k:]),iter(rotated[:k])
    stream=[[next(schedules[t]),t] for t in pattern(k,style)]
    return stream[::-1] if shift%2 else stream


def route(label,t):
    assert label in ARMS and t in (0,1)
    return ("old" if t else "new") if label=="route" else label


def trials(model,r,group):
    rng=Random(seed(model,r)+731+group*2321)
    slots=permutation(rng,range(B))
    for shift in permutation(rng,range(B)):
        for k,style in permutation(rng,SHAPES):
            yield dict(shift=shift,k=k,style=style,sequence=trace(slots,shift,k,style),
                       order=permutation(rng,ARMS))


def rows(model,r,group):
    return [v for v in read(DATA) if v["model"]==model and int(v["run"])==r and int(v["group"])==group]


def validate():
    t=read(DATA)
    assert len(t)==3*SETS*B*33
    assert len({(x["model"],x["source"],x["start"]) for x in t})==len(t)
    assert len({(x["model"],x["sha"]) for x in t})==len(t)
    for m in MODELS:
        for r in range(3):
            for g in order(m,r):
                sample=rows(m,r,g)
                n=1 if m=="tiny" else 16
                assert [(int(v["slot"]),int(v["i"])) for v in sample]==[(j,i) for j in range(B) for i in range(n)]
                assert sorted(Counter(v["slot"] for v in sample).values())==[n]*B
    assert len(SHAPES)==14
    return len(t)
