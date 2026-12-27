"""Fixed choices for the historical Paddle #45312 intervention."""
from itertools import product
from random import Random
from .tail_order_design import WIDTHS,PREP

PT=45312
KNOWN={(8192,64),(131072,4),(131072,5),(262144,4),(262144,5)}
KS=(*range(1,10),25,32,64)
BLOCK={8192:64,32768:256,131072:512,262144:512}
WIDTH={64:8192,256:32768,512:131072}
ORDERS=("rise","fall")
HISTORY=("old","aa","new")
TESTS=("block","capacity","both")


def arm(b,s):
    return f"b{b}c{s}"


SPECIAL={arm(b,s):(b,s) for b,s in product(WIDTH,(1,5))}
ARMS=(*HISTORY,*SPECIAL)
REPLICAS={a:(WIDTH[b],4 if s==1 else 64) for a,(b,s) in SPECIAL.items()}


def native(n,k):
    assert k in KS
    return BLOCK[n],min(max(k//5,1),5)


def settings():
    return [dict(pr=PT,op="topk",index=i,m=1,n=n,k=k,t="f32",mode=1,inner=1,groups=1,
                 flags=0,known=int((n,k) in KNOWN)) for i,(n,k) in enumerate(product(WIDTHS,KS))]


def plan(c):
    b,s=native(c["n"],c["k"])
    return dict(chosen=arm(b,s),block=arm(256,s),capacity=arm(b,5),both=arm(256,5))


def seed(r):
    return 9234621+3790011*r


def schedule(r):
    q=settings()
    Random(seed(r)+9837).shuffle(q)
    return q


def symbol(b,s):
    return f"_ZN6paddle9operators12KeMatrixTopKIfLi{s}ELi{b}EEEvPT_iPlPKS2_iiiiib"


def valid_node(nodes,b,s):
    z,=nodes
    assert z==dict(kind=0,kernel=symbol(b,s),status=0,grid=[1,1,1],block=[b,1,1],shared=0)


def check_paths(c,nodes):
    assert set(nodes)==set(ARMS)
    for a in ("old","aa"):
        valid_node(nodes[a],256,5)
    valid_node(nodes["new"],*native(c["n"],c["k"]))
    for a,(b,s) in SPECIAL.items():
        valid_node(nodes[a],b,s)
    assert nodes["new"]==nodes[plan(c)["chosen"]]
