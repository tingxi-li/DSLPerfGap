"""K3c. Fill the FP32 cells absent from the original K3b design."""
from random import Random

from .score_path_design import grid as initial
from .score_path_design import seed as base_seed


def grid(k):
    cases=initial(k)
    covered={(t["n"],t["q"]) for t in cases if t["dtype"]=="fp32"}
    return [dict(t,dtype="fp32") for t in cases if t["dtype"]=="bf16" and (t["n"],t["q"]) not in covered]


def seed(k,r):
    return base_seed(k,r)+5766231


def order(k,r):
    cases=grid(k)
    Random(seed(k,r)).shuffle(cases)
    return cases
