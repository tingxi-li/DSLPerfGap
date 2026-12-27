"""Fixed real-site panel for three controlled edits of one historical merge."""
from random import Random
from .shift_design import MODELS,REPS,sites,PHASES
from .soft_scope_build import PR,EARLY,INV,BOTH,PATCHES

ARMS=("old","aa","new","bb",*PATCHES)
TARGETS={"old":("new",*PATCHES),"new":PATCHES}
CONTROL=dict(old="aa",new="bb")
FRIEND={EARLY:"new",BOTH:INV}
PADDING={49:0,64:64,144:112,196:60,256:0}


def images(r):
    assert 0<=r<=3
    order=list(range(3925))
    Random(2414613).shuffle(order)
    off=1600+32*r
    return order[off:off+1+REPS]


def seed(model,r):
    return 36631821+17281*MODELS.index(model)+68891*r


def validate(c,traces):
    from .framework_check import validate
    from .vtrace_design import config
    args=config(dict(c,op="softmax"),PR,"f16",1)
    assert set(traces)==set(ARMS)
    validate(args,{a:traces[a] for a in ("old","aa","new")})
    node,=traces["new"]
    n=c["n"]
    assert n in PADDING
    expected={49:"S2_fLi6",64:"4int2fLi6"}.get(n,"4int2fLi8")
    assert "18WarpSoftmaxForwardI6__half"+expected+"ELb0E" in node["kernel"]
    assert node["block"]==[32,4,1] and node["grid"]==[(c["m"]+3)//4,1,1]
    for a in ("bb",*PATCHES):
        assert traces[a]==traces["new"]
    return args
