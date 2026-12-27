from unittest import TestCase
from .reduction_bounds import RANK,checked_groups,cells,classify,compare,summary,by,CONFIG,TILES


def phase(label,names,run=0,valid=True):
    fixed=dict(pr=952,run=run,m=1,n=4096,k=128,phase=label)
    for a in names:
        yield dict(kind="check",arm=a,passed=valid or a!="new",**fixed)
    for prep in ("repeat","evict"):
        values={a:[(1.4 if a in ("heuristic","new") else .8 if a=="k4n512" else 1.)]*31 for a in names}
        yield dict(kind="time",order=[list(names)]*31,prep=prep,samples=values,valid=valid,**fixed)


SIMPLE=("aa","torch","old","new")
DETAIL=(*SIMPLE,"heuristic",*TILES)


class TestGroups(TestCase):
    def test_resets(self):
        records=[*phase("noninner",DETAIL),*phase("leading",SIMPLE,valid=False),*phase("trailing",SIMPLE)]
        runs=list(checked_groups(records))
        self.assertEqual([len(c) for t,c in runs],[10,10,4,4,4,4])
        self.assertEqual([c["new"] for t,c in runs],[1,1,0,0,1,1])

    def test_incomplete(self):
        q=list(phase("leading",SIMPLE))
        for broken in (q[1:],q[:-1],q[:-1]+q[-2:-1],q[:-1]+list(phase("trailing",SIMPLE)),q+q[-1:]):
            with self.assertRaises(AssertionError):
                list(checked_groups(broken))

    def test_counterfactual(self):
        self.assertEqual(RANK,4)
        observations=[]
        for r in (2,1,0):
            records=[dict(kind="grid",m=1,n=4096,k=128,ctas={a:1 for a in DETAIL},
                          meta=dict(TILE_K=64,TILE_N=512)),*phase("noninner",DETAIL,r),
                     *phase("leading",SIMPLE,r),*phase("trailing",SIMPLE,r)]
            observations.extend(cells(records))
        out=dict(tiles=[],axes=[])
        for grouped in by(observations,CONFIG).values():
            for kind,item in classify(grouped):
                out[kind].append(item)
        self.assertEqual(len(out["tiles"]),10)
        self.assertEqual(len(out["axes"]),6)
        self.assertEqual(sum(t["strict_recovered"] for t in out["tiles"]),10)
        self.assertTrue(all(t["strict"]=="loss" for t in out["axes"]))
        self.assertEqual(len(list(summary(out))),16)

    def test_threshold(self):
        q=[dict(checks={k:True for k in SIMPLE},samples={k:[12. if k=="new" else 10.]*31 for k in SIMPLE})
           for _ in range(3)]
        self.assertEqual(compare(q,"new",("old","aa"))["label"],"other")
        q[1]["samples"]["aa"]=[12.]*31
        self.assertEqual(compare(q,"new",("old","aa"))["label"],"unstable")
