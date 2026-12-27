"""Token-count and expert-sharing intervention grids."""
DIMS={
    # E, k, hidden, intermediate per rank, TP, reported rows
    "maverick":(128,1,5120,1024,8,(1,2,4,8,16,24,32,48,64,96)),
    "r1":(256,8,7168,256,8,(1,2,4,8,16)),
    "coder":(160,8,6144,320,8,(1,2,4,8,16)),
    "gptoss":(128,4,2880,720,4,(1,2,4,8,16)),
    "nano":(128,6,2688,1856,1,()),
    "olmoe":(64,8,2048,1024,1,()),
    "qwenmoe":(60,4,2048,1408,1,()),
}


def boundary(key):
    e,k,*_=DIMS[key]
    return e//(4*k)


def shapes(key):
    t=boundary(key)
    return sorted({1,2,t-1,t,t+1})


def patterns(key,m,tied):
    if tied:
        assert m==boundary(key)
        return (1,m)
    return [0,*sorted({1,min(m,2),min(m,4),m})]


def grid():
    for key in DIMS:
        for m in shapes(key):
            for tied in range(1+int(m==boundary(key))):
                for p in patterns(key,m,tied):
                    yield key,m,tied,p


def public():
    for key,values in DIMS.items():
        for m in values[-1]:
            yield key,m
