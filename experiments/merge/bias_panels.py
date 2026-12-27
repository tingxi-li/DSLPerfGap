"""Memory-bounded private captures, with all paired denominators in each panel."""
from random import Random

from .bias_design import ARMS,seed

REFS=("old","aa","new")
PANELS={"scope":REFS+("native","first","rest","grid"),
        "choice":REFS+("narrow","screen","frequent","positive")}


def sequence(key,r,batch,dtype):
    names=list(PANELS)
    Random(seed(key,r,"full")+9801*batch+213*(dtype=="fp32")+707).shuffle(names)
    return names


def panel(arm):
    if arm in PANELS["scope"]:
        return "scope"
    if arm in PANELS["choice"]:
        return "choice"
    raise ValueError(arm)


def check():
    a,b=map(set,PANELS.values())
    assert len(a)==len(b)==7 and a&b==set(REFS) and a|b==set(ARMS)
