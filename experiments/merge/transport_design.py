"""Matched Git comparison on every input in the six positive release grids."""
import random

from .build import HERE
from .design import read

TASK={8:6818,41:2752,56:1112,106:13321,111:16828,116:20331}
GRIDS={8:12,41:12,56:9,106:11,111:11,116:16}
ARMS=("old","new","prior","merged","aa")
CHECKS={"task":("old","new"),"git":("prior","merged"),"aa":("prior","aa"),
        "before":("old","prior"),"after":("new","merged")}
SMOKE={8:(5,0),41:(7,9),56:(3,8),106:(0,1,2,5),111:(6,8,4),116:(0,7,8,15)}


def seed(i,r):
    return 1_000_000_000+100_000_000*r+100_000*i


def order(i,r):
    cases=[row for row in read(HERE/"workloads.csv") if int(row["id"])==i]
    dev,*rest=cases
    assert len(cases)==GRIDS[i] and int(dev["minimum"])==0
    random.Random(12357+i+1000*r).shuffle(rest)
    return [dev]+rest
