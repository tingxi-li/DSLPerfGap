"""D4, SGLang. The PR lineage and the public issue concern different paths."""
from dataclasses import dataclass
from random import Random

from .decode_history_source import HISTORY
from .review_fix_design import CASES,Case

ARMS=(*HISTORY,"aa","zz")
DUP={"aa":"parent","zz":"fix"}
PHASES=("stage1","both")
MENU=tuple((p,a) for p in PHASES for a in ARMS)
BATCHES=(1,4,16,64,256)
CONTROLS=(4,16,64)
BLOCKS=31
SEED=0
LAYERS=8


@dataclass(frozen=True)
class Published:
    batch:int
    cache:str
    forced:int=0
    length:int=9000
    mla:bool=False
    mode:str="published"

    @property
    def key(self):
        return f"public-{self.cache}-{self.forced}-{self.batch}"

    @property
    def dimensions(self):
        return 8,1,256,256

    @property
    def tiles(self):
        return 1

    def cap(self,sm):
        return 128 if self.forced else 8

    def requested(self,sm):
        if self.forced:
            return self.forced
        # The actual split selection in a benchmark run comes from SGLang.
        return Case.requested(self,sm)

    def live(self,sm):
        return Case.live(self,sm)

    def extent(self,sm,arm):
        return Case.extent(self,sm,arm)


PUBLIC=[Published(b,k,s) for k in ("fp8","bf16") for s in (0,36)
        for b in (CONTROLS if s else BATCHES)]
ALL=(*CASES,*PUBLIC)
INDEX={t.key:t for t in ALL}
assert len(ALL)==len(INDEX)==47


def seed(r):
    return 1203307+r*9614437


def schedule(r,support):
    values=[v for v in ALL if getattr(v,"cache","bf16") in support]
    Random(seed(r)+311).shuffle(values)
    return values


def side(a):
    return DUP.get(a,a)


def copies(c):
    return LAYERS if c.mode=="published" else 16


def geometry(c,sm,a):
    before=side(a)=="parent"
    cap=c.cap(sm)
    g=c.extent(sm,"base" if before else "fixed")
    return dict(cap=cap,requested=c.requested(sm),live=c.live(sm),width=g,
                stride=0 if before or g==cap else g,
                early=int(not before and c.mode=="deterministic"))


def describe(c,sm):
    return dict(name=c.key,batch=c.batch,mode=c.mode,n=c.length,mla=int(c.mla),
                heads=list(c.dimensions),cache=getattr(c,"cache","bf16"),forced=getattr(c,"forced",0),
                copies=copies(c),layers=LAYERS if c.mode=="published" else 1,
                plans={k:geometry(c,sm,k) for k in ARMS})
