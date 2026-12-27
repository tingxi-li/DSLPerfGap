"""Cost caps, tied scores and exact mixtures for threshold-only screens."""
from fractions import Fraction
from itertools import product
import unittest

from .frontier import curve,envelope


def brute(pts,budget):
    # Independent exact enumeration for half-integer caps and small counts.
    values=[0]
    for a,b in product(pts,pts):
        x,y=a["unsupported"],b["unsupported"]
        if x<=budget:
            values.append(a["hit"])
        if x<budget<y:
            w=Fraction(budget-x,y-x)
            values.append((1-w)*a["hit"]+w*b["hit"])
    return max(values)


class FrontierTests(unittest.TestCase):
    def test_ties(self):
        a=[dict(harm=i,score=f) for i,f in ((1,1.25),(0,1.25),(1,1.5),(1,2),(0,3))]
        c=list(curve(a,"harm"))
        self.assertEqual(len(c),5)
        self.assertEqual(envelope(c,0)["mixed"],0)
        self.assertEqual(envelope(c,.5)["mixed"],1.5)
        self.assertEqual(envelope(c,1)["deterministic"],3)
        self.assertEqual(envelope(c,1)["at_most"],2)
        self.assertEqual(list(curve(a[::-1],"harm")),c)

    def test_finite(self):
        for seq in product([0,1],repeat=6):
            x=[dict(plus=t,score=1.1+j) for j,t in enumerate(seq)]
            pts=list(curve(x,"plus"))
            for h in range(2*seq.count(0)+1):
                cap=Fraction(h,2)
                best=envelope(pts,float(cap))
                self.assertAlmostEqual(best["mixed"],float(brute(pts,cap)))
                self.assertLessEqual(best["deterministic"],best["mixed"]+1.e-9)
                self.assertLessEqual(best["mixed"],sum(seq)+1.e-9)

    def test_singleton(self):
        c=list(curve([dict(harm=1,score=2)],"harm"))
        self.assertEqual(envelope(c,0)["mixed"],1)
        self.assertEqual(envelope(list(curve([],"harm")),0)["mixed"],0)


if __name__=="__main__":
    unittest.main()
