"""Matched launch preparation in the two LightLLM changes with ordinary-call losses."""
from random import Random
from .build import HERE,RESULTS
from .light_design import construct
from .stats import lower_rank
PRS=(1675,1676)
DIRECT=("old","aa","new","pool","bound")
GRAPH=("g_old","g_aa","g_new")
ARMS=DIRECT+GRAPH
CONDITIONS=("wall","write","event","lead")
READOUTS=("wall","return","write","write_return","event","lead")
TESTS=dict(new=("new",("old","aa")),pool=("pool",("old","aa")),bound=("bound",("old","aa")),
           graph=("g_new",("g_old","g_aa")),buffers=("pool",("new",)),prepare=("bound",("pool",)))
CYCLES=3645000
BLOCKS=31
RANK=lower_rank(BLOCKS,141*6*6*2*2*2*2)
assert RANK==3
ROOT=RESULTS/"light_clock"
DRY=HERE/"attempts/light_clock_preflight"


def seed(p,r):
    assert p in PRS and r in range(4)
    return 109071643+100031*p+127*r


def inputs(p,r):
    return 604197+100000*p+12311*r


def plan(p,r):
    g=construct(p)[0]
    assert len(g)==(75 if p==1675 else 66)
    Random(seed(p,r)).shuffle(g)
    return g


def order(p,r,i):
    rng=Random(seed(p,r)+21131431+239*i)
    return [[(x,rng.sample(ARMS,len(ARMS))) for x in rng.sample(CONDITIONS,len(CONDITIONS))]
            for _ in range(BLOCKS)]
