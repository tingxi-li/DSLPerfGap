"""Check recorded launches against the exact four compiler outputs."""
from math import ceil
from .bounds_design import ARMS


def machine(rows):
    result={}
    for t in rows:
        key=t["arm"],int(t["precision"]),int(t["dimension"]),int(t["width"])
        assert key not in result and (t["kernel"]=="selection")== (key[-1]==0)
        assert int(t["words"])>0 and int(t["registers"])>0
        assert len(t["instructions"])==64
        result[key]=t
    assert len(result)==80
    return result


def stats(c,traces,lookup):
    assert traces.keys()==ARMS.keys()
    rows=c["m"]
    g=[min(rows,65535),ceil(rows/65535),1]
    dim=1 if rows==1 else 2
    p=next((w for w in (32,128,1024,2048) if w>=c["k"]),0) if c["ordered"] else 0
    result={}
    for tag,(source,override) in ARMS.items():
        series=traces[tag]
        assert len(series)==1+int(bool(p))
        cap=override or (1024 if source in ("prior","reverted") else 512)
        bx=min(32*ceil(c["n"]/32),cap)
        counts=[t for t in series if "gatherTopK" in t.get("kernel","")]
        sel,=counts
        match=lookup[source,c["dtype"],dim,0]
        assert sel["kernel"]==match["name"] and sel["block"]==[bx,1,1] and sel["shared"]==0
        if p:
            rank,=[t for t in series if "bitonicSortKVInPlace" in t.get("kernel","")]
            assert rank["kernel"]==lookup[source,c["dtype"],dim,p]["name"] and rank["block"]==[p//2,1,1]
        assert all(t["kind"]==0 and t["status"]==0 and t["grid"]==g for t in series)
        result[tag]=dict(dimension=dim,rows=rows,blocks=g[0]*g[1],threads=bx,width=p,
                         **{v:match[v] for v in ("stack","registers","spill_stores","spill_loads","instructions")})
    return result
