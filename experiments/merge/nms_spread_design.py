"""One grid of translated locations applied to the public NMS generator."""
import base64
from hashlib import sha256
from math import isqrt

import numpy as np

from .nms_design import (REPEATS, THRESHOLD, counts, greedy, inputs, occupancy, stages)
from .stats import lower_rank

GROUPS = (1,16,256,1024,4096)
MODES = ("draw","rank")


def anchors():
    return [x for x in inputs("public") if 5000<x.n<=25000]


def grid(smoke):
    for x in anchors():
        for c in ((1,256,x.n) if smoke else (*GROUPS,x.n)):
            for which in MODES:
                yield x,c,which


def key(x,g,which):
    return f"spread-{x.n}-{x.classes}-{g}-{which}"


def seed(r):
    assert r in range(4)
    return 7182026+107*r


def endpoint(x):
    phase="batch" if x.classes else "one"
    return phase,stages(x)[phase][0]


FAMILY=5*(len(GROUPS)+1)*len(MODES)*8
RANK=lower_rank(REPEATS,FAMILY)


def reference(boxes,scores,labels,cells):
    """First-per-cell test plus exact fallback greedy for any remaining overlaps."""
    n=len(scores)
    ids=labels*n+cells
    order=np.argsort(-scores,kind="stable")
    _,first,inverse=np.unique(ids[order],return_index=True,return_inverse=True)
    top=order[first[inverse]]
    box=boxes[order]
    head=boxes[top]
    intersection=np.maximum(np.minimum(box[:,2:],head[:,2:])-np.maximum(box[:,:2],head[:,:2]),0).prod(1)
    union=(box[:,2:]-box[:,:2]).prod(1)+(head[:,2:]-head[:,:2]).prod(1)-intersection
    assert (union>0).all()
    miss=intersection/union<=np.float32(THRESHOLD)
    keep=np.zeros(n,bool)
    keep[order[first]]=True
    for k in np.unique(ids[order[miss]]):
        loc=np.flatnonzero(ids==k)
        hits=greedy(boxes[loc],scores[loc],labels[loc])
        keep[loc[hits]]=True
    return order[keep[order]],len(first)


def transformed(initial,g,which):
    boxes,scores,idx=initial
    n=len(scores)
    assert 1<=g<=n<=32768 and which in MODES
    assert boxes.shape==(n,4) and scores.shape==idx.shape==(n,)
    assert boxes.dtype==scores.dtype==np.float32 and idx.dtype==np.int64
    assert (boxes>=0).all() and (boxes<11).all() and (idx>=0).all()
    if which=="rank":
        order=np.argsort(-scores,kind="stable")
        value=np.empty_like(scores)
        value[order]=np.arange(n,0,-1,dtype=np.float32)/32768
        assert np.array_equal(np.argsort(-value),order)
        scores=value
    cells=np.arange(n,dtype=np.int64)%g
    side=isqrt(g-1)+1
    shift=16*np.stack([cells%side,cells//side,cells%side,cells//side],axis=1)
    exact=boxes.astype(np.float64)+shift
    moved=exact.astype(np.float32)
    error=moved.astype(np.float64)-exact
    perturb=float(abs(error).max())
    sides=float(abs(error[:,2:]-error[:,:2]).max())
    assert perturb<.001 and sides<.002 and (moved[:,2:]>moved[:,:2]).all()
    keep,lower=reference(moved,scores,idx,cells)
    assert lower<=len(keep)<=n
    assert g!=n or len(keep)==n
    return (moved,scores,idx),keep,dict(grid=g,side=side,occupied=lower,coord_error=perturb,side_error=sides)


def packed(initial):
    return [base64.b64encode(np.ascontiguousarray(t).tobytes()).decode("ascii") for t in initial]


def unpacked(data,n):
    shapes=[(n,4),(n,),(n,)]
    return tuple(np.frombuffer(base64.b64decode(bits,validate=True),dtype=dt).reshape(shape)
                 for bits,dt,shape in zip(data,("<f4","<f4","<i8"),shapes,strict=True))


def certificate(data,expected):
    box,scores,idx=data
    n=len(scores)
    hist=counts(idx)
    def digest(x):
        return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return dict(n=n,kept=len(expected),nclasses=len(hist),sizes=hist,occupancy=occupancy(hist),
                threshold=THRESHOLD,ties=n-len(np.unique(scores)),
                kept_ties=len(expected)-len(np.unique(scores[expected])),
                boxes=digest(box),scores=digest(scores),labels=digest(idx),oracle=digest(expected),
                dtype="float32",invalid_area=0)
