"""Oracle for two FP32 perturbations of one fixed collection of boxes."""
from hashlib import sha256
from itertools import product

import numpy as np

from .nms_design import REPEATS, SENTINEL
from .stats import lower_rank

COUNTS = (8192,10240,12288)
WIDTHS = (2,8,32,128,512,0)  # zero specifies the whole input
PHASES = ("one","suffix")
CELLS = ("below_big","equal_big","below_small","equal_small")
ARMS = ("host","host_aa","device")
# Pairs of score or threshold changes. The last contrast divides two score effects.
EDGES = {"threshold_big":(0,1), "threshold_small":(2,3), "score_below":(0,2), "score_equal":(1,3)}
CONTRASTS = (*EDGES,"interaction")
FAMILY = len(COUNTS)*len(WIDTHS)*len(PHASES)*(len(CELLS)+len(CONTRASTS))*8
RANK = lower_rank(REPEATS,FAMILY)
KEY = ("n","size","phase","name")


def seed(r):
    assert r in range(4)
    return 2092403+53*r


def grid(smoke=False):
    for n,z in product((1024,1536) if smoke else COUNTS,WIDTHS):
        yield n,z or n


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def integer(x):
    return int(np.float32(x).view(np.uint32))


def frame(n, size, r):
    assert 2<=size<=n<=16384 and n%size==0
    width = 1 << (size-1).bit_length()
    row = np.arange(n,dtype=np.int64)
    pos = row%size
    large = pos==0
    # Shape and values are represented exactly, including at the maximum input.
    y = (row//size)*2
    x = np.maximum(0,pos-1)
    boxes = np.stack([x,y,np.where(large,width,x+1),y+1],axis=1).astype(np.float32)
    permutation = np.random.default_rng(seed(r)+n).permutation(n)
    order = np.argsort(permutation)
    coords = np.ascontiguousarray(boxes[permutation])
    scores = np.float32(1.)-np.arange(1,n+1,dtype=np.float32)*np.float32(2.**-24)
    assert (np.diff(scores.view(np.int32))==-1).all()
    cut = np.float32(1./width)
    lower = np.nextafter(cut,np.float32(0))
    assert integer(cut)-integer(lower)==1
    # Rank r indexes the r-th highest score. Inverse permutation maps object to input row.
    variants = {}
    for name in CELLS:
        equal = name.startswith("equal")
        swap = name.endswith("small")
        ranked = order.copy()
        if swap:
            ranked[::size],ranked[1::size] = order[1::size],order[::size]
        score = np.empty_like(scores)
        score[ranked] = scores
        chosen = np.ones(n,dtype=bool) if equal else pos!=1 if swap else large
        keep = ranked[chosen]
        address = np.flatnonzero(chosen)
        cnt = int((n+63)//64)
        words = int(np.sum(cnt-address//64))
        limit = float(cut if equal else lower)
        variants[name] = (score,limit,ranked,keep,words)
    return coords,variants


def bits(n, size, name):
    """All overlaps from the star in each group, in score order."""
    assert name in CELLS
    dest = np.zeros((n,(n+63)//64),dtype=np.uint64)
    if name.startswith("below"):
        row = np.arange(n,dtype=np.int64)
        hubs = (row//size)*size+int(name.endswith("small"))
        other = row!=hubs
        i = np.minimum(row,hubs)[other]
        j = np.maximum(row,hubs)[other]
        np.bitwise_or.at(dest,(i,j//64),np.uint64(1) << (j%64).astype(np.uint64))
    for k in range(1,dest.shape[1]):
        dest[64*k:64*(k+1),:k] = np.int64(SENTINEL).view(np.uint64)
    return dest.view(np.int64)


def record(n,size,name,boxes,z,mask):
    score,limit,order,keep,words=z
    return dict(n=n,size=size,name=name,width=1<<(size-1).bit_length(),groups=n//size,
                swapped=2*n//size if name.endswith("small") else 0,limit=limit,
                fp32=integer(limit),kept=len(keep),updates=words,boxes=digest(boxes),scores=digest(score),
                order=digest(order),expected=digest(keep),bits=digest(mask))


def tag(cell,arm):
    return cell+"/"+arm


def arms():
    return [tag(q,k) for q,k in product(CELLS,ARMS)]
