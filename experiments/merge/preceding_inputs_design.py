"""T2. Original I and J workload definitions. Synthetic seeds remain unchanged."""
from random import Random

from . import ggml_design as gg,ort_design as on
from .predecessor_design import schedule

STUDIES=("ggml","ort")
PHASE={"ggml":"direct","ort":"graph"}
SIZES={"ggml":119,"ort":340}


def initial(study,r):
    assert r in (0,1,2)
    return 3182377+STUDIES.index(study)*11988+r


def draw(study,q,r):
    p,i=q["pr"],q["index"]
    if study=="ggml":
        key=p*1000+i if p!=18343 else q["n"]*1727+q["m"]*19+q["y"]*7+q["z"]
        return 1_500_000_000+r*500_000_000+key
    assert study=="ort"
    return 1_000_000_000*(1+r)+p*1000+q["source_id"]


def params(study,q):
    if study=="ggml":
        return q
    return on.state(q)


def sequence(study,r):
    if study=="ggml":
        jobs=[dict(q,op=gg.CASES[p][0]) for p in gg.CASES if p not in (18930,18362)
              for q in gg.inputs(p) if q["core"]]
    else:
        assert study=="ort"
        jobs=[q for p in on.OPS for q in on.grid(p) if q["core"]]
    assert len(jobs)==SIZES[study]
    assert len({(q["pr"],q["index"]) for q in jobs})==len(jobs)
    assert all(0<=q["index"]<17 and bool(q["dev"])==(q["index"]==0) for q in jobs)
    Random(initial(study,r)).shuffle(jobs)
    return jobs


def ordering(q,r):
    return schedule("aten",q,r)
