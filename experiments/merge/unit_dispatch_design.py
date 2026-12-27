"""Recheck all unit reversals and transfer a source-level prediction to unused widths."""
from collections import Counter
from itertools import product
import json
from random import Random

from .build import HERE
from .design import read
from .unit_dispatch_build import TOP,RMS,TARGETS
from .stats import write_csv

PREP={"cold":"evict","repeat":"repeat"}
BASE=("old","aa","new")
EXTRA={TOP:("copy","c1","c2","c5"),RMS:("copy","four","split","shift4","shift1")}
ARMS={p:BASE+EXTRA[p] for p in TARGETS}
PUBLIC={TOP:(30000,300000),RMS:(40960,81920,102400)}
PREDICT={TOP:(266240,288768,323584,348160),RMS:(49152,57344,73728,90112)}
POSITIONS={TOP:(-2,-1,0,1),RMS:(-1,0,1,4)}
CHANGED={TOP:-1,RMS:1}
FILE=HERE/"unit_dispatch_grid.csv"


def settings(p):
    assert p in TARGETS
    pairs=[]
    if p==TOP:
        pairs.extend((m,n,"seen" if n==300000 else "contrast") for m,n in product((1,10),PUBLIC[p]))
        pairs.extend((m,n,"predict") for m,n in product((1,10),PREDICT[p]))
    else:
        pairs.extend((1024,n,"seen") for n in PUBLIC[p])
        pairs.extend((1024,n,"predict") for n in PREDICT[p])
        pairs.extend((m,n,"contrast") for m,n in product((512,1023,1025),PUBLIC[p]))
        pairs.extend((m,n,"contrast") for m,n in product((128,1024),(4096,32768)))
    for pair,(m,base,topic) in enumerate(pairs):
        for step in POSITIONS[p]:
            n=base if p==TOP else base+step
            k=10+step if p==TOP else 1
            yield dict(pr=p,index=4*pair+POSITIONS[p].index(step),group=pair,topic=topic,
                       base=base,step=step,m=m,n=n,k=k,op="topk" if p==TOP else "rms",
                       t="f32" if p==TOP else "bf16",mode=int(p==TOP),inner=1,flags=0,groups=1,dist="iid")


def verify(write=False):
    tests=[q for p in TARGETS for q in settings(p)]
    assert len(tests)==len({(t["pr"],t["m"],t["n"],t["k"]) for t in tests})==128
    assert Counter((t["pr"],t["topic"]) for t in tests)=={
        (TOP,"seen"):8,(TOP,"predict"):32,(TOP,"contrast"):8,
        (RMS,"seen"):12,(RMS,"predict"):16,(RMS,"contrast"):52}
    legacy=[t for t in read(HERE/"framework_grid.csv") if int(t["pr"]) in TARGETS]
    near=[(int(t["pr"]),json.loads(t["params"])) for t in read(HERE/"neighbors_grid.csv")
          if int(t["pr"]) in TARGETS]
    earlier={(int(t["pr"]),int(t["n"])) for t in legacy}|{(p,v["n"]) for p,v in near}
    for t in tests:
        if t["topic"]=="predict":
            assert (t["pr"],t["n"]) not in earlier
        if t["topic"]=="seen" and (t["step"] in (0,-1) or (t["pr"]==RMS and t["step"]==1)):
            assert any(p==t["pr"] and all(v[k]==t[k] for k in ("m","n","k","t")) for p,v in near)
    if write:
        write_csv(FILE,tests)
    assert read(FILE)==[{k:str(v) for k,v in t.items()} for t in tests]
    return tests


def seed(p,r):
    return 271412+p*41009+r*120371


def order(p,r):
    out=list(settings(p))
    Random(seed(p,r)+273).shuffle(out)
    return out


def data_seed(t,r):
    return seed(t["pr"],r)+t["group"]*197+11


def path(t,arm):
    # Use the same host conditions including the instrumented opt-outs.
    if arm in ("old","aa"):
        return "old"
    if t["pr"]==TOP:
        return arm if arm in ("c1","c2","c5") else "c"+str(max(1,min(t["k"]//5,5)))
    n,m=t["n"],t["m"]
    if arm in ("split","shift1") or n%4:
        return "split"
    if arm in ("four","shift4") or n%8 or m>1024 or n//m<32:
        return "v4"
    return "v8"


def pairs(t):
    checks={"native":("new","old"),"copy":("copy","new")}
    if t["pr"]==TOP:
        checks.update(cap1=("c1","old"),cap2=("c2","old"),cap5=("c5","old"),
                      lowering=("c1","c2"),widening=("c2","c1"))
    else:
        checks.update(narrow=("four","old"),fallback=("split","old"),
                      unaligned=("shift1","old"),half=("shift4","old"),
                      disabling=("split","new"),alias4=("shift4","four"),alias1=("shift1","split"))
    return checks


def captured(t,items):
    from .framework_check import signature
    assert set(items)==set(ARMS[t["pr"]])
    views={}
    for arm,events in items.items():
        mode=path(t,arm)
        keys=[u for u in events if u["kind"]==0]
        assert len(keys)==len(events) and all(u["status"]==0 and min(u["grid"]+u["block"])>0 for u in keys)
        names=sorted(u["kernel"] for u in keys)
        if mode=="old":
            assert len(names)==1
        elif mode.startswith("c"):
            assert len(names)==1 and "KeMatrixTopKIfLi"+mode[1]+"E" in names[0]
        elif mode.startswith("v"):
            assert len(names)==1 and "vectorized_rms_norm_kernel" in names[0] and "fLi"+mode[1]+"E" in names[0]
        else:
            assert len(names)==2 and any("RowwiseMomentsCUDAKernel" in v for v in names)
            assert any("RMSNormForwardCUDAKernel" in v for v in names)
        key=signature(events,True)
        assert views.setdefault(mode,key)==key
    assert len(set(views.values()))==len(views)
    return views


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    cases=verify(parser.parse_args().freeze)
    print("cases",len(cases),Counter((t["pr"],t["topic"]) for t in cases))
