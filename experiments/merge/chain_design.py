"""Q. Inherit every development anchor and every fixed 16-query panel from K/L/M."""
from random import Random

from . import aten_design,lanes_design,lm_design

DESIGNS={"aten":aten_design,"lanes":lanes_design,"lm":lm_design}
PHASES=("cold1","warm1","cold16","warm16")
ARMS=("old","aa","new")
BLOCKS=31


def seed(source,run):
    return 9123450+100*tuple(DESIGNS).index(source)+run


def length(name):
    assert name in PHASES
    return 16 if name.endswith("16") else 1


def workload(source):
    expected={"aten":8,"lanes":7,"lm":8}
    z=[q for q in DESIGNS[source].verify() if q["core"]]
    assert len(z)==17*expected[source] and len({q["pr"] for q in z})==expected[source]
    for pr in {q["pr"] for q in z}:
        rows=[q for q in z if q["pr"]==pr]
        assert [q["index"] for q in rows]==list(range(17)) and rows[0]["dev"]
    return z


def sequence(source,run):
    qs=workload(source)
    Random(seed(source,run)+434).shuffle(qs)
    return qs
