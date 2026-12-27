"""Before timing, fix the full set of paired admissions with no original positive."""
from random import Random
from pathlib import Path
from .build import HERE,RESULTS
from .design import read
from .warper_design import VOCAB
from .greedy_plan import documents

ARG,SCAN,MASK,LOG=10441,103314,115013,32396
FOUR,THREE,DW,PRE=4233,10891,125362,51131
TEXT=(ARG,SCAN,MASK,LOG)
VISION=(FOUR,THREE,DW,PRE)
OP={ARG:"argmax",SCAN:"cumsum",MASK:"triangle",LOG:"logsoftmax",FOUR:"transpose",
    THREE:"transpose",DW:"depthwise",PRE:"prelu"}
KEYS={**{p:("tiny","qwen") for p in TEXT},FOUR:("lite","ssd"),THREE:("lite","ssd"),
      DW:("mobile2",),PRE:("srvgg",)}
ALL=tuple((p,m) for p in OP for m in KEYS[p])
assert len(ALL)==14
ARMS=("old","aa","new")
PHASES=("local","full","site","first")
BLOCKS=31
SITES={"tiny":1,"qwen":1,"lite":10,"ssd":10,"mobile2":17,"srvgg":33}
ROOT=RESULTS/"unflagged"
DRY=HERE/"attempts/unflagged_preflight"
WEIGHTS=HERE/"unflagged_weights.csv"
SOURCES=HERE/"unflagged_sources.csv"
SITE_LIST=HERE/"unflagged_sites.csv"


def inputs(model,r,batch,context):
    if model in ("tiny","qwen"):
        return documents(model,r,batch)
    images=read(HERE/"nms_images.csv")
    if r==3:
        items=images[:3]*3
    else:
        items=[v for v in images if v["role"]=="measurement" and int(v["run"])==r]
    assert len(items)>=batch
    return [dict(slot=int(v["slot"]),sha256=v["sha256"],id=v["image_id"]) for v in items[:batch]]


def seed(p,m,r):
    return 50371604+6007*ALL.index((p,m))+143509*r


def scopes(model):
    return PHASES[:2] if SITES[model]==1 else PHASES


def plan(p,m,r):
    assert (p,m) in ALL and 0<=r<=3
    if p in TEXT:
        windows=((128,0),(512,0)) if p==MASK else ((512,0),(512,511))
        spec=[("decode" if k else "prefill",b,"f16",n,k) for n,k in windows for b in (2,8)]
    elif p in (FOUR,THREE):
        spec=[("head",b,t,320 if m=="lite" else 300,0) for b in (2,8) for t in ("f32","f16")]
    elif p==DW:
        spec=[("classification",b,"f32",k,0) for b in (1,8) for k in (160,224)]
    else:
        spec=[("upscale",b,"f32",k,0) for b in (1,4) for k in (64,128)]
    cases=[dict(pr=p,op=OP[p],model=m,index=j,context=a,batch=b,dtype=t,length=n,prefix=k,
                vocab=VOCAB.get(m,0),sites=SITES[m]) for j,(a,b,t,n,k) in enumerate(spec)]
    Random(seed(p,m,r)).shuffle(cases)
    return cases


def sites(c):
    if c["pr"] in TEXT:
        op=c["op"]
        n,b=c["length"],c["batch"]
        shape=[b,n,n] if c["pr"]==MASK else [b,c["vocab"]]
        return [dict(name=op,shape=shape)]
    z=[x for x in read(SITE_LIST) if x["model"]==c["model"] and int(x["width"])==c["length"]]
    assert len(z)==c["sites"] and [int(x["index"]) for x in z]==list(range(len(z)))
    return [dict(name=x["name"],shape=[c["batch"],int(x["c"]),int(x["h"]),int(x["w"])]) for x in z]


def cohort(dest):
    q=[v for v in read(dest/"review_panels.csv") if v["both"]=="1"]
    f=[v for v in read(dest/"fw_published_panels.csv") if v["paired"]=="1"]
    assert (len(q),len(f))==(9,8)
    flags={int(v["pr"]):int(v["confirmed"]) for v in q}
    flags.update({int(v["pr"]):int(v["harm"]) for v in f})
    assert len(flags)==17 and sum(flags.values())==8
    assert {p for p,n in flags.items() if not n}==set(OP)|{77098}
    return {int(t["pr"]):t["url"] for t in q+f}
