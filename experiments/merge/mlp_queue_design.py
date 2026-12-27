"""Match the NF4 models and requests, with a separate shuffle of measurement blocks."""
from random import Random

from .build import HERE,RESULTS
from .clock_design import N,BLOCKS,TRIALS,seed as full_seed

DELAY=9720000
PRE=HERE/"attempts/mlp_preflight"
FOLDER=RESULTS/"mlp_queue"


def seed(p,m,r):
    return full_seed(p,m,r)+6000000


def names(i):
    return [f"model.layers.{i}.mlp.{q}_proj" for q in ("gate","up","down")]


def plan(p,m,r,h):
    rng=Random(2100000000+seed(p,m,r)*1000+h)
    def ordered():
        a=list(TRIALS)
        rng.shuffle(a)
        return [list(x) for x in a]
    return [[ordered() for _ in range(1 if r==3 else BLOCKS)] for _ in range(1 if r==3 else N)]
