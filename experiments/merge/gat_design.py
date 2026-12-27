"""P. Observed graph calls, controlled batching and replacement count."""
from random import Random

from .build import HERE
from .design import read

GRID=HERE/"gat_grid.csv"
MASKS=("old","aa","first","layer","ptr","soft","new","stock")
SKIP=("old","aa","new","stock")
ROUNDS=31


def seed(r):
    return 433541000+r


def cases():
    for k in (1,8,64,256):
        yield dict(sample="Cora",copies=k,queries=2708*k,group=0)
    for g in range(3):
        for b in (1,8,64,256):
            yield dict(sample="three_hop",copies=1,queries=b,group=g)


def phases(q):
    phases=["csr"]
    if q["sample"]=="Cora":
        phases+=["coo","module","index","ptr"]
    return phases


def arms(phase):
    return MASKS if phase=="csr" else (SKIP[:-1] if phase=="index" else SKIP)


def mask(phase,arm):
    assert arm in arms(phase)
    if arm=="stock":
        return -1
    n=12 if phase=="csr" else (4 if phase=="module" else 1)
    full=(1<<n)-1
    if arm=="new":
        return full
    return dict(old=0,aa=0,first=1,layer=15,ptr=0x999,soft=0x666)[arm]


def counters(phase,arm):
    value=max(mask(phase,arm),0)
    if phase=="coo":
        return [0]*4
    if phase=="index":
        return None
    if phase=="ptr":
        return [1,1,value,1]
    if phase=="module":
        return [4,15,value,9]
    assert phase=="csr"
    return [12,4095,value,0x999]


def grid():
    rows=[]
    for i,(spec,row) in enumerate(zip(cases(),read(GRID),strict=True)):
        assert all(str(v)==row[k] for k,v in spec.items()) and int(row["index"])==i
        spec.update(index=i,n=int(row["n"]),m=int(row["m"]),maximum=int(row["maximum"]),
                    counts=row["counts"],ids=row["ids"],adj=row["adj"])
        assert 1<spec["n"]<=2708*spec["copies"] and spec["m"]>=spec["n"]>=spec["queries"]
        assert all(len(spec[k])==64 for k in ("counts","ids","adj"))
        if spec["sample"]=="Cora":
            assert spec["n"]==2708*spec["copies"] and spec["m"]==13264*spec["copies"]
        rows.append(spec)
    assert len(rows)==16 and sum(len(phases(q)) for q in rows)==32
    return rows


def sequence(r):
    z=grid()
    Random(seed(r)+810).shuffle(z)
    return z
