"""Exact factorization and layout repetition for FlagGems #12859."""
from math import ceil,prod
import json

from .build import HERE
from .design import read

PR=12859
PARTS={0:(2,4,8),8:(2,4,8,16,32,64,128,256),9:(17,241),11:(7,73)}
VARIANTS=("old","new","aa","nobreak","unmasked","split8")


def screen():
    rows={int(r["index"]):json.loads(r["params"]) for r in read(HERE/"history_inputs.csv")
          if int(r["id"])==PR}
    for i,choices in PARTS.items():
        spec=rows[i]
        d,=spec["axes"]
        shape=spec["shape"]
        n=shape[d]
        o,w=prod(shape[:d]),prod(shape[d+1:])
        assert spec["dtype"]=="f16" and o*n*w<2**31
        assert all(n%p==0 and o*p<=65535 for p in choices)
        yield dict(index=i,shape=shape,axis=d,n=n,outer=o,inner=w)


def scale():
    for n,sizes in [
        (1024,(16,64,104,108,112,216,432,864,1728)),
        (4096,(16,108,432)),
        (16384,(16,108))]:
        for o in sizes:
            yield dict(n=n,outer=o,inner=128)


def trace(o,n,w,count):
    """Two unmodified any_dim calls, with a view between the input and the first."""
    assert n%count==0 and o*count<=65535
    def launch(height,depth):
        if w==1 and depth<=8192:
            bn=1<<(depth-1).bit_length()
            bm=max(1,min(32,1024//bn))
            return ceil(height/bm),1,"rows"
        bi=min(128,1<<(w-1).bit_length())
        br=min(1<<(depth-1).bit_length(),max(16,2048//bi))
        return ceil(w/bi)*height,ceil(depth/br),"columns"
    first=launch(o*count,n//count)
    second=launch(o,count) if count!=1 else (0,0,"")
    return dict(parts=count,first_grid=first[0],first_steps=first[1],first_path=first[2],
                second_grid=second[0],second_steps=second[1],second_path=second[2],
                temp_bytes=o*w*count if count!=1 else 0)


def workload(n,o,pattern):
    assert n%16==0
    if pattern=="packed":
        late=ceil(o/8)
    else:
        assert pattern=="dispersed"
        late=o
    return dict(grid=o,slow_programs=late,full=n//16,
                steps=o-late+late*(n//16),late_columns=16*o,hit_columns=128*o)
