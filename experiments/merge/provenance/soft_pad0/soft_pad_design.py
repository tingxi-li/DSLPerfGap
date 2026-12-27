"""A fixed column split at 144 for FP16 Swin-B, three fresh images."""
from itertools import product
from random import Random
from .soft_round_design import SPECIAL,HISTORY,SITE,MODEL,SOURCE,entry,PHASES
from .soft_pad_build import PRS,TYPES,EARLY

VALUES={"k":-1.,"z":0.,"a":2.**-64,"b":2.**-140}
CONTROLS={i+j:(VALUES[i],VALUES[j],144.) for i,j in product(VALUES,repeat=2)}
MARKS={"left":(1.,-1.,144.),"right":(-1.,1.,144.)}
EXTRA=112*9216
# Effects in each arithmetic form and ratios of the two responses.
TERMS={"left":("ba","aa"),"right":("ab","aa"),"joint":("bb","aa"),
       "coupling":("bb","aa","ba","ab"),"replace_l":("ak","kk"),
       "replace_r":("ka","kk"),"replace_both":("aa","kk"),"zero":("az","aa")}


def arms(pr):
    return (*HISTORY,*TYPES,*((EARLY,) if pr==31821 else ()))


def commands(pr):
    return {f"{p}_{a}_{k}":(p,a,k) for p in SOURCE for a in arms(pr)
            for k in (CONTROLS if a in TYPES else ("kk",))}


def images(r):
    frame=list(range(3925))
    Random(2414613).shuffle(frame)
    return [frame[1440+32*r]]


def seed(r):
    return 2216353+89172*r


def verify_nodes(pr,nodes,wide):
    from .framework_check import validate
    from .vtrace_design import config
    c=config(dict(entry(),op="softmax"),pr,"f16",1)
    assert set(nodes)==set(arms(pr)) and set(wide)==set(TYPES)
    validate(c,{a:nodes[a] for a in HISTORY})
    src,=nodes["new"]
    assert src["kernel"]==SPECIAL[pr]
    if pr==31821:
        assert nodes[EARLY]==nodes["new"]
    for a in TYPES:
        x,=nodes[a]
        y,=wide[a]
        assert y==x==dict(src,kernel=src["kernel"]+"PKf")
