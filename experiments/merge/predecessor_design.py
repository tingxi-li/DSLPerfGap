"""T. Independent schedule randomization with mirrored duplicate placement."""
from random import Random

from .chain_design import BLOCKS,DESIGNS,workload

BODY={"old":"old","aa":"old","new":"new","bb":"new","prior_old":"old","prior_new":"new"}
TARGETS=("old","aa","new","bb")
NATURAL=("two_old","two_new","pair")
PHASES=(*NATURAL,"assigned")
MIRROR={"old":"new","new":"old","aa":"bb"}
PREV=("old","new")
COUNT={"two_old":3,"two_new":3,"pair":2,"assigned":8}


def seed(study,r):
    assert r in (0,1,2)
    return 8819162+tuple(DESIGNS).index(study)*251+r


def sequence(study,r):
    qs=workload(study)
    Random(seed(study,r)+5681).shuffle(qs)
    return qs


def schedule(study,q,r):
    gen=Random(seed(study,r)+int(q["pr"])*1000003+int(q["index"])*15679)
    def permute(names):
        return gen.sample(list(names),len(names))
    capture=permute(BODY)
    order=permute(PHASES)
    plan={v:[] for v in PHASES}
    for _ in range(BLOCKS):
        first=permute(MIRROR)
        plan["two_old"].append([["",k] for k in first])
        plan["two_new"].append([["",MIRROR[k]] for k in first])
        plan["pair"].append([["",k] for k in permute(PREV)])
        plan["assigned"].append([[p,k] for p in permute(PREV) for k in permute(TARGETS)])
    return capture,order,plan


def conditions():
    yield from ((None,k) for k in BODY)
    yield from ((p,k) for p in PREV for k in TARGETS)


def ident(p,k):
    return p+"_"+k if p else k
