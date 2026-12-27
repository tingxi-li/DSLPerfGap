"""One dynamic parameter changes only the final Softmax numerator at tiny probabilities."""
from random import Random
from .shift_design import PHASES,sites
from .soft_round_build import PRS,TYPES

MODEL="g06n"
SITE=454
SOURCE=("native","m64","m160","off","flat")
POWER=(64,100,112,116,120,122,124,125,126,127,128,132,136,140,144,148,149)
LEVELS={"keep":-1.0,"zero":0.0,**{str(t):2.**-t for t in POWER}}
HISTORY=("old","aa","new")
ARMS=(*HISTORY,*TYPES)
BASE="64"
SCORE={"native":100,"m64":64,"m160":160,"off":0,"flat":None}
SPECIAL={30217:"_ZN6paddle9operators18WarpSoftmaxForwardI6__halffLi8EEEvPT_PKS3_iii",
         31821:"_ZN6paddle9operators18WarpSoftmaxForwardI6__half4int2fLi8ELb0EEEvPT_PKS4_iii"}


def entry():
    z,=[t for t in sites(MODEL) if t["site"]==SITE]
    assert (z["m"],z["n"],z["excluded"])==(9216,144,580608)
    return z


def images(r):
    positions=list(range(3925))
    Random(2414613).shuffle(positions)
    return [positions[1300+32*r]]


def seed(r):
    return 716911+12048217*r


def commands():
    return {f"{p}_{a}_{k}":(p,a,k) for p in SOURCE for a in ARMS for k in
            (LEVELS if a in TYPES else ("keep",))}


def verify_nodes(pr,entries):
    from .framework_check import validate
    from .vtrace_design import config
    args=config(dict(entry(),op="softmax"),pr,"f16",1)
    assert set(entries)==set(ARMS)
    validate(args,{a:entries[a] for a in HISTORY})
    src,=entries["new"]
    assert src["kernel"]==SPECIAL[pr]
    for arm in TYPES:
        node,=entries[arm]
        assert node==dict(src,kernel=src["kernel"]+"PKf")
