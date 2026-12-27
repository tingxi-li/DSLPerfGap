"""D2. Same upstream handoff, two successive corrections and 31 settings."""
from dataclasses import asdict,dataclass
from itertools import product
from random import Random
from math import log2

ARMS=("base","aa","draft","grid","fixed")
PHASES=("both","stage1","stage2")
MENU=tuple(product(PHASES,ARMS))
LENGTHS=(1024,4096,16384)
BATCHES=(1,2,3,4,8)
COPIES=16
BLOCKS=31
MAX_LENGTH=131072


def div(n,d):
    return (n+d-1)//d


def power(n):
    return 1<<(n-1).bit_length()


@dataclass(frozen=True)
class Case:
    batch:int
    length:int
    mode:str
    mla:bool=True

    @property
    def key(self):
        return f'{self.mode}-{self.length}-{self.batch}' if self.mla else "development"

    @property
    def dimensions(self):
        return (16,1,576,512) if self.mla else (64,8,64,64)

    @property
    def tiles(self):
        h,k,_,_=self.dimensions
        return k*div(h//k,16)

    def cap(self,sm):
        if self.mode=="deterministic":
            return MAX_LENGTH//256
        return max(8,min(power(sm),power(div(MAX_LENGTH,32))))

    def requested(self,sm):
        if self.mode=="deterministic":
            return div(self.length,256)
        ext=int(sm*max(log2(self.length/64),1))
        quota=min(self.cap(sm), div(ext,self.batch*self.tiles))
        return div(self.length,div(self.length,quota))

    def live(self,sm):
        return div(self.length,32*div(self.length,32*self.requested(sm)))

    def extent(self,sm,arm):
        assert arm in ARMS
        cap=self.cap(sm)
        if arm in ("base","aa"):
            return cap
        if arm=="draft":
            return min(32,cap)
        return min(cap,max(32,power(div(sm,self.batch*self.tiles))))

    def description(self,sm):
        return dict(**asdict(self),key=self.key,cap=self.cap(sm),tiles=self.tiles,
                    shape=list(self.dimensions),requested=self.requested(sm),live=self.live(sm),
                    extent={a:self.extent(sm,a) for a in ARMS})


CASES=[Case(b,n,k) for b,n,k in product(BATCHES,LENGTHS,("normal","deterministic"))]
CASES.append(Case(64,4096,"deterministic",False))
BY_NAME={t.key:t for t in CASES}


def seed(r):
    return 11170504+226923*r


def schedule(r):
    cells=CASES.copy()
    Random(seed(r)+1).shuffle(cells)
    return cells
