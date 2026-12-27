"""Fixed RPN model panel and checks with no CUDA or model dependency."""
from collections import Counter
from itertools import product
from random import Random
from .bounds_design import ARMS as CODE
from .nms_assets import TWO_STAGE,verify

VERSION="0.23.0+cu126"
SOURCE="17eb939224b28c435839b7958c6ab25765f041c151be1cf137507dd0e4d5ddd5"
FACTORS=("fp32","amp")
LEVELS=dict(faster=5,mobile=3,mask=5)
DEFAULT=dict(faster=1000,mobile=150,mask=1000)
LOCAL=("old","aa","cap","new")
ALL=LOCAL+("first","rest","native")
PREP={"cold":"evict","repeat":"repeat"}
CONFIGS=("default","short","long")
CASES={f"{k}-{dt}":(k,dt) for k,dt in product(TWO_STAGE,FACTORS)}


def limit(model,config):
    return dict(default=DEFAULT[model],short=32,long=2000)[config]


def seed(group,r,smoke):
    return 21897661+list(CASES).index(group)*1124103+r*25014+107*int(smoke)


def requests(group,r,smoke):
    data=[v for v in verify()[1] if int(v["run"])==r and v["role"]==("preflight" if smoke else "measurement")]
    assert len(data)==(1 if smoke else 12)
    seq=list(product(data,CONFIGS))
    Random(seed(group,r,smoke)+1).shuffle(seq)
    return seq


def schedule(arm,n):
    assert arm in ALL and n>=2
    if arm=="first":
        return ["new"]+["old"]*(n-1)
    if arm=="rest":
        return ["old"]+["new"]*(n-1)
    return [arm]*n


def resource(v):
    assert v["status"]==0 and v["kind"]==0 and v["shared"]==0 and v["grid"]==[1,1,1]
    return (v["kernel"],tuple(v["block"]))


def expected(lookup,config,tag):
    src,over=CODE[tag]
    cap=over or (512 if src=="landed" else 1024)
    selection=lookup[src,config["dtype"],1,0]
    w=next(n for n in (32,128,1024,2048) if n>=config["k"])
    bitonic=lookup[src,config["dtype"],1,w]
    return [(selection["name"],(min(32*((config["n"]+31)//32),cap),1,1)),
            (bitonic["name"],(w//2,1,1))]


def verify_graph(trace,lookup,calls,arm,local=False):
    # The driver need not return nodes in a launch order.
    assert trace
    if arm=="native":
        assert not local
        return
    allowed={v["name"] for v in lookup.values()}
    nodes=Counter(resource(v) for v in trace if v.get("kernel","") in allowed)
    plan=[arm] if local else schedule(arm,len(calls))
    required=Counter(e for c,t in zip(calls,plan,strict=True) for e in expected(lookup,c,t))
    assert nodes==required,(nodes,required)
    if local:
        assert len(trace)==2
