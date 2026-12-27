"""K2c. Frozen four-way comparisons over deployment and operator changes."""
from random import Random

from .family_frame import selected
from .flat_assets import BATCHES,REPS

BLOCKS=21
LAYOUTS=("native","packed")
ARMS=("n_old","n_aa","n_new","p_old","p_aa","p_new","p_mix")
ENDPOINTS=(("n_old","n_aa"),("n_old","n_new"),("p_old","p_aa"),("p_old","p_new"),
           ("p_old","p_mix"),("p_new","p_mix"),("n_old","p_old"),("n_new","p_new"))
MARGINS=(.01,.02,.05)


def seed(model,r):
    return 531979+311*list(selected()).index(model)+7001*r


def order(model,r):
    cells=list(BATCHES)
    Random(seed(model,r)).shuffle(cells)
    return cells


def sequence(model,r,b):
    requests=list(range(REPS))
    Random(seed(model,r)+9973*b).shuffle(requests)
    return requests


def activation(a):
    return "native" if a.startswith("n_") else "packed"


def choose(a,hit):
    assert a in ARMS
    return "new" if a.endswith("_new") or (a=="p_mix" and not hit) else "old"


def expected(site,arm):
    # A contiguous input can have a nonzero storage offset. Fresh
    # contiguous copies made for strided inputs restore alignment.
    has_offset=bool(site["wmod"] or site["bmod"])
    return "two" if (site["postmod"] or (has_offset and choose(arm,has_offset)=="new")) else "vector"


def verify_graph(trace,plans):
    assert set(trace)==set(ARMS)
    result={}
    for a,row in trace.items():
        layout=activation(a)
        calls=plans[layout]
        base=trace[a[0]+"_old"]
        shifted=sum(expected(v,a)=="two" and expected(v,a[0]+"_old")=="vector" for v in calls)
        assert row["nodes"]==base["nodes"]+shifted
        assert row["moments"]==base["moments"]+shifted
        assert row["affine"]==base["affine"]+shifted
        assert row["vector"]==base["vector"]-shifted
        assert base["vector"]>=sum(expected(v,a[0]+"_old")=="vector" for v in calls)
        if a.endswith("_aa"):
            assert row==base
        result[a]=dict(total=len(calls),changed=shifted,new=sum(
            choose(a,v["wmod"] or v["bmod"])=="new" for v in calls),
            same=base["other"]==row["other"])
    return result
