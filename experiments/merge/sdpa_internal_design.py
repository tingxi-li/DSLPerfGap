"""Explicit call versus actual CUDA SDPA exposure on the same request."""
from random import Random

from .score_path_assets import definition
from .score_path_design import TEXT, expected

MODEL="qwen"
ARMS=("stock",)+tuple(h+"_"+a for h in TEXT for a in ("old","aa","first","new","restore"))
BLOCKS=15


def grid():
    info=definition(MODEL)
    entries=[(1024,1024,"fp32",False)]+[(1025,q,"fp32",False) for q in (1,2,128,1024,1025)]
    entries+=[(1025,1025,"fp32",True),(1025,1025,"bf16",False)]
    return [dict(index=i,model=MODEL,dtype=dt,n=n,q=q,prefix=n-q,expand=int(e),
                 heads=info["heads"],kv=info["kv"],width=info["width"],layers=info["layers"])
            for i,(n,q,dt,e) in enumerate(entries)]


def seed(r):
    return 38140337+r*101


def order(r):
    a=grid()
    Random(seed(r)).shuffle(a)
    return a


def requests_order(r,i):
    a=list(range(3))
    Random(seed(r)+827*i+4301).shuffle(a)
    return a


def contrasts():
    for h,p in TEXT.items():
        for a in ("aa","first","new","restore"):
            yield h+"_old",h+"_"+a,p
        yield h+"_new",h+"_restore",p
        yield h+"_first",h+"_new",p


def signature(q,arm,trace,plan,stock):
    assert trace["explicit"]==0 and trace["layers"]==q["layers"]
    assert trace["queries"]==q["heads"] and trace["keys"]==(q["kv"] if trace["gqa"] else q["heads"])
    assert trace["masked"]==(1<q["q"]<q["n"])
    assert trace["causal"]==(q["q"]==q["n"])
    assert trace["gqa"]==int(not trace["masked"] and not q["expand"])
    stock_calls=sum(stock["routes"].values())
    assert stock_calls in (0,q["layers"])
    assert plan["missing"]==0 and plan["nodes"]>0 and len(plan["other"])==64
    assert sum(plan["geometry"].values())==sum(plan["routes"].values())==stock_calls
    if arm=="stock":
        assert plan==stock and not trace["calls"]
    else:
        assert trace["calls"]==stock_calls
        assert plan["routes"]==(expected(arm,q,True) if stock_calls else {})
    return dict(hits=stock_calls,same_other=int(plan["other"]==stock["other"]))
