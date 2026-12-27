from fractions import Fraction as F
from random import Random
from unittest import TestCase

from .consumer_signs import ALPHA,paired,tail,required,classify
from .check_consumer_uniform import pvalue


def group(n,c,d=True):
    return dict(**paired([100.0]*n,([102.0] if d else [98.99])*c+[100.0]*(n-c)),
                run=1,base="old",request=0)


class Evidence(TestCase):
    def test_one_sided_tails(self):
        for n in (15,21,31):
            for c in range(n+1):
                self.assertEqual(tail(n,c),pvalue(n,c))
        self.assertEqual(ALPHA,F(1,24960))
        self.assertEqual([required(n) for n in (13,15,21,31)],[14,15,20,27])

    def test_exact_boundary(self):
        q=paired([100]*15,[101.0]*6+[99.0]*6+[101.000001]*2+[98.999999])
        self.assertEqual((q["loss"],q["gain"]),(2,1))
        self.assertEqual(F(q["num"],q["den"]),F(101,100))
        with self.assertRaises(AssertionError):
            paired([1]*15,[1.00000003]*15)

    def test_intersection(self):
        x=group(21,20)
        z=group(21,21)
        other=group(21,19)
        y=classify("loss",[x,z]*18)
        self.assertEqual((y["loss_all_medians"],y["loss_uniform"],y["loss_every_block"]),(1,1,0))
        self.assertEqual(y["loss_p"],float(tail(21,20)))
        self.assertEqual(classify("loss",[x,z,other])["reason"],"signs")
        self.assertEqual(classify("loss",[x,z,group(21,10)])["reason"],"median")
        self.assertEqual(classify("gain",[group(15,15,False)])["gain_every_block"],1)

    def test_primary_not_relaxed(self):
        for action in ("unstable","invalid","bounded","unresolved"):
            out=classify(action,[group(31,31)])
            self.assertEqual((out["loss_uniform"],out["reason"]),(0,"no_claim"))
        self.assertEqual(classify("invalid",[])["loss_p"],"")
        with self.assertRaises(AssertionError):
            classify("gain",[])

    def test_disjoint_signs(self):
        r=Random(211)
        for n in (15,21,31):
            x=paired([100.0]*n,[r.randrange(950,1051)/10 for _ in range(n)])
            self.assertLessEqual(x["loss"]+x["gain"],n)
