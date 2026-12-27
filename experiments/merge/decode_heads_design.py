"""M2e. Two groupings of the same data, replicated heads and zero padding."""
from dataclasses import asdict,dataclass
from itertools import product
from random import Random

from .backend_design import PAGE,request_order
from .decode_split_design import points

MODEL="qwen"
LENGTHS=(64,65,256)
LAYOUTS=("compact","fixed")
BLOCKS=31
COPIES=16
COUNTS=(2,4,8)
WIDTHS=(64,128)
EXTRA=(6,13)
DUP={"g4r4":"aa","g64r64":"bb"}
ARMS={f"g{g}r{r}":(g,r) for g,r in [(4,4),(64,4),(4,64),(8,64),(16,64),(32,64),(64,64)]}
ARMS.update({b:ARMS[a] for a,b in DUP.items()})


@dataclass(frozen=True)
class Shape:
    layout:str
    h:int
    k:int
    d:int

    @property
    def name(self):
        return f"{self.layout}-{self.h}-{self.k}-{self.d}"

    def coordinates(self):
        return dict(code=self.name,**asdict(self))

    def query(self):
        return [a for a in range(14) for _ in range(1+int(self.h==16 and a in EXTRA))]

    def cache(self):
        return [a for a in range(2) for _ in range(self.k//2)]

    def recover(self):
        ids=self.query()
        return [ids.index(a) for a in range(14)]

    def verify(self):
        assert self.layout in LAYOUTS
        assert (self.h,self.k,self.d)==(14,2,64) or self.h==16 and self.k in COUNTS and self.d in WIDTHS
        assert self.h%self.k==0
        assert len(self.query())==self.h and len(self.cache())==self.k
        assert [self.query()[a] for a in self.recover()]==list(range(14))
        for i,source in enumerate(self.query()):
            assert self.cache()[i//(self.h//self.k)]==source//7

    def pitches(self):
        h,k,d=(self.h,self.k,self.d) if self.layout=="compact" else (16,8,128)
        return dict(q=[h*d,d,1],k=[PAGE*k*d,k*d,d,1],a=[h*64*(d+2),64*(d+2),d+2,1])


def levels():
    for mode in LAYOUTS:
        yield Shape(mode,14,2,64)
        for k,d in product(COUNTS,WIDTHS):
            yield Shape(mode,16,k,d)


SHAPES={a.name:a for a in levels()}
MENU=tuple(product(SHAPES,ARMS))


def seed(r):
    return 3170023+994127*r


def schedule(r,smoke=False):
    group=[q for q in points(MODEL) if q["n"] in LENGTHS]
    assert tuple(q["n"] for q in group)==LENGTHS
    Random(seed(r)+50).shuffle(group)
    return [(q,request_order(MODEL,r,q["n"],1)[:1 if smoke else 5]) for q in group]
