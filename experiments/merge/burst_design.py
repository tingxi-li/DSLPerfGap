"""Inputs and matching rules for schedule sensitivity of the framework extension."""
from random import Random

from .framework_design import GROUPS,grid
from .framework_check import signature,validate

EXCLUDED=(43226,46535,65711)
SCHEDULES={"cold":("evict",1),"repeat":("repeat",1),"eight":("repeat",8)}
FAMILY=900*3*2*2*3


def seed(group,r):
    return 412983+int(r)*3489371+list(GROUPS).index(group)*1033763


def values(c,r):
    return 10**9*(r+6)+int(c["pr"])*1024+int(c["source_id"])


def order(group,r):
    cases=[c for p in GROUPS[group] if p not in EXCLUDED for c in grid(p)]
    Random(seed(group,r)).shuffle(cases)
    return sorted(cases,key=lambda c:0 if c["dev"] else 1 if c["core"] else 2)


def compare_nodes(c,short,long):
    digests=validate(c,short)
    assert set(short)==set(long)
    for arm,ns in short.items():
        assert signature(ns*8,True)==signature(long[arm],True)
    return digests
