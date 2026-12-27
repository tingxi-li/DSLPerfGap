"""Integer summation for the relevant range of softmax values."""
from fractions import Fraction
import unittest
import numpy as np

from .support_prefix import BASE,SCALE,STEPS,ULP,plan,threshold,validate


class SupportTests(unittest.TestCase):
    def test_ulp(self):
        q=np.float32(.8)
        self.assertEqual(float(np.nextafter(q,np.float32(1))),threshold(1))
        self.assertEqual(float(np.nextafter(q,np.float32(0))),threshold(-1))
        self.assertEqual(ULP*5,5*(BASE*5-4*SCALE))

    def test_inclusive(self):
        a,b=plan(np.asarray([.8,.1,.1,1.e-22],dtype=np.float32))
        self.assertEqual(a["count"],1)
        self.assertEqual(b[0]["count"],1)
        self.assertEqual(b[1]["count"],3)
        self.assertEqual(b[1]["equal"],2)
        with self.assertRaises(AssertionError):
            validate(dict(b[1],prior=0))

    def test_exact(self):
        rng=np.random.default_rng(96351)
        for x in (np.ones(1024),rng.uniform(size=13),rng.uniform(size=719),rng.uniform(size=4096)):
            v=np.sort((x/x.sum()).astype(np.float32))[::-1]
            a,b=plan(v)
            totals=[]
            s=Fraction()
            for u in v:
                s+=Fraction(float(u))
                totals.append(s)
            for k,t in [(Fraction(4,5),a)]+[(Fraction(threshold(i)),b[i]) for i in STEPS]:
                pos=next(ix for ix,y in enumerate(totals) if y>=k)
                self.assertEqual(int((v>=v[pos]).sum()),t["count"])
                self.assertEqual(Fraction(t["bound"],SCALE),totals[t["count"]-1])

    def test_impossible(self):
        with self.assertRaises(ValueError):
            plan(np.asarray([.3,.2],np.float32))
        with self.assertRaises(AssertionError):
            plan(np.asarray([.4,.5,.1],np.float32))
