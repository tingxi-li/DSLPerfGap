"""D3. Historical schedule, a no-grouping control and a grid-dependent loop step."""
from dataclasses import dataclass
from itertools import product
from random import Random

from .review_fix_design import CASES,Case,div

BLOCKS=31
COPIES=16
HIST=("base","aa","fixed","bb")
FLAT=("flat","flat_live")
STATIC=("loop32","loop64","loop128","loop_cap","loop_live")
RUNTIME=("rt32","rt64","rt128","rt_live")
ARMS=HIST+FLAT+STATIC+RUNTIME
DUPS={"base":"aa","fixed":"bb"}
CENTERS=(8192,16384)
BATCHES=(1,3,4,8)
REPLACE=("split_step: tl.constexpr = SPLIT_STRIDE","split_step = tl.num_programs(2)")


@dataclass(frozen=True)
class Group:
    case:Case
    trio:bool=False

    @property
    def key(self):
        return "edge-"+str(self.case.length)+"-"+str(self.case.batch) if self.trio else self.case.key

    @property
    def members(self):
        if self.trio:
            return tuple(Case(self.case.batch,self.case.length+d,"deterministic") for d in (-1,0,1))
        return (self.case,)

    @property
    def jobs(self):
        return tuple(product(range(len(self.members)),ARMS))

    def describe(self,sm):
        return dict(key=self.key,edge=self.trio,center=self.case.length,
                    members=[t.description(sm) for t in self.members],jobs=self.jobs)


GROUPS=[Group(t) for t in CASES]+[Group(Case(b,n,"deterministic"),True)
                                 for n,b in product(CENTERS,BATCHES)]
INDEX={t.key:t for t in GROUPS}
assert len(INDEX)==len(GROUPS)==39 and len(ARMS)==15


def seed(r):
    return 1203407023+559903*r


def schedule(r):
    groups=GROUPS.copy()
    Random(seed(r)+17).shuffle(groups)
    return groups


def code(t):
    assert t.count(REPLACE[0])==1 and REPLACE[1] not in t
    return t.replace(*REPLACE)


def extent(c,sm,arm):
    """Number of programs per head tile. Dynamic scheduling reads this from gridDim.z."""
    assert arm in ARMS
    cap=c.cap(sm)
    live=c.live(sm)
    if arm in ("base","aa","flat","loop_cap"):
        return cap
    if arm in ("fixed","bb"):
        return c.extent(sm,"fixed")
    if arm.endswith("_live"):
        return live
    return int(arm.removeprefix("loop").removeprefix("rt"))


def stride(c,sm,arm):
    """Positive enables looping. Runtime replaces the step only after branch selection."""
    if arm in ("base","aa",*FLAT):
        return 0
    if arm in RUNTIME:
        return 1
    if arm in ("fixed","bb") and extent(c,sm,arm)==c.cap(sm):
        return 0
    if arm=="loop_live":
        return c.cap(sm)
    return extent(c,sm,arm)


def assignment(c,sm,arm):
    width=extent(c,sm,arm)
    step=width if arm in RUNTIME else stride(c,sm,arm)
    end=c.requested(sm)
    return [tuple(range(i,end,step)) if step else (i,) for i in range(width)]


def plan(c,sm,arm):
    width=extent(c,sm,arm)
    live=c.live(sm)
    assert 0<live<=c.requested(sm)<=c.cap(sm)
    rows=assignment(c,sm,arm)
    work=[tuple(i for i in row if i<live) for row in rows]
    assert sorted(i for row in work for i in row)==list(range(live))
    return dict(width=width,stride=stride(c,sm,arm),step=width if arm in RUNTIME else stride(c,sm,arm),
                blocks=c.tiles*c.batch*width,busy=c.tiles*c.batch*min(live,width),
                empty=c.tiles*c.batch*max(0,width-live),longest=max(map(len,work)),reused=sum(len(z)>1 for z in work),
                cap=c.cap(sm),requested=c.requested(sm),live=live,per_split=32*div(c.length,32*c.requested(sm)))
