"""CI coverage, independent menu ranking, input pairing and exact sampling."""
from collections import Counter
import unittest

from .design import rank_grid
from .suite_design import (TOP,RMS,FEATURES,MENUS,PLANS,draw,check,ordering,records,sequence)
from .suite_evidence import read_all,verify
from .suite_interaction import contrast,limits,RANK
from .suite_report import policies,ties


class Suite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all=check()
        cls.grids={p:[v for v in cls.all if v["pr"]==p] for p in PLANS}

    def test_evidence_exists(self):
        source=read_all()
        self.assertEqual(len(verify(source)),654)
        self.assertEqual(sum(int(q["n_runs"])>0 for q in source["heads"]),4)
        self.assertEqual(len(records(TOP)),528)
        self.assertEqual(len(records(RMS)),60)
        self.assertEqual(sum(q["ci"] and q["perf"] for q in self.grids[TOP]),4)
        self.assertFalse(any(q["ci"] and q["held"] for q in self.all))
        self.assertEqual(sum(q["ci"] and q["view"] for q in self.grids[RMS]),25)
        self.assertEqual(sum(q["ci"] and q["view"] and q["n"]%4!=0 and q["width"]%4==0
                             for q in self.grids[RMS]),10)
        for p,n in PLANS.items():
            self.assertEqual(len(self.grids[p]),n)
            self.assertEqual(len({tuple(q["index"] for q in sequence(p,r)) for r in range(3)}),3)

    def test_shared_inputs(self):
        d=self.grids[TOP]
        cases=list(ties([dict(v,valid=0,phase="direct") for v in d]))
        self.assertEqual(Counter(z["duplicate"] for z in cases),{0:57,1:99})
        for q in cases:
            for r in range(3):
                self.assertEqual(draw(d[q["regular"]],r),draw(d[q["requested"]],r))
            self.assertNotEqual(draw(d[q["regular"]],0),draw(d[q["regular"]],1))

    def test_fast_ranks(self):
        for p in PLANS:
            d=self.grids[p]
            for name in MENUS:
                z=[dict(q) for q in d if not q["dev"] and q[name]][:94]
                a=ordering(d[0],z)
                rank_grid([d[0].copy(),*z])
                for label in FEATURES:
                    self.assertEqual(a[label],[v["index"] for v in sorted(z,key=lambda q:q[label])])

    def test_budget(self):
        for p in PLANS:
            d=self.grids[p]
            for name in MENUS:
                z=[dict(q,valid=1,phase="direct",seconds0=2,alarm=1,alarm2=0,harmed=1,harm2=0)
                   for q in d if q[name]]
                obs=list(policies(name,z,dict(d[0],phase="direct")))
                self.assertTrue(obs)
                for t in obs:
                    n=len([x for x in z if not x["dev"]])
                    self.assertEqual(t["n"],n)
                    target=t["scale"]=="relative"
                    self.assertEqual(t["located"],int(target))
                    self.assertEqual(t["seconds"],2*(1 if target else min(t["budget"],n)))
                z[0]["valid"]=0
                self.assertFalse(list(policies(name,z,dict(d[0],phase="direct"))))

    def test_contrast(self):
        self.assertGreater(RANK,0)
        d=limits(range(1,32))
        t=contrast(d,d)
        self.assertEqual(t["effect"],1)
        self.assertAlmostEqual(t["low"]*t["high"],1)
        self.assertLess(t["low"],1)
        self.assertEqual(contrast(limits([2.]*31),limits([4.]*31)),
                         dict(low=2.,high=2.,effect=2.))


if __name__=="__main__":
    unittest.main()
