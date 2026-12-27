"""NMS boundary test. This module is also used before loading Torch."""
import random

CENTERS=(16320,16384,16448)
MODES=("native","early","middle","late")
GEOMETRY=("disjoint","same")
DATA=tuple((n,"disjoint") for n in sorted({k-j for k in CENTERS for j in (0,1)}|{16385}))+(
    (16383,"same"),(16384,"same"))
ARMS={"op":("host","host_aa","device","divide","divide_aa","skip_mul"),
      "copy":("fresh","fresh_aa","reuse")}
PAIRS={8766:("host","host_aa","device"),1704:("divide","divide_aa","skip_mul"),
       0:ARMS["copy"]}
BLOCKS=23
GUARDS=("MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_")
assert len(DATA)==9


def mask(n):
    return n*((n+63)//64)*8


def policy(mode):
    if mode=="native":
        return {}
    k=CENTERS[MODES.index(mode)-1]
    return dict(zip(GUARDS,map(str,((mask(k-1)+mask(k))//2,128*1024**2))))


def seed(r):
    return 562114+999*r


def schedule(r,smoke):
    v=[t for t in DATA if not smoke or t[0] in (16383,16384)]
    random.Random(seed(r)+301).shuffle(v)
    return v


def processes(r):
    m=list(MODES)
    random.Random(seed(r)+16).shuffle(m)
    return m
