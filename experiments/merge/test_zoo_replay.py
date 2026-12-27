from itertools import product
from statistics import median
from unittest import TestCase

from .zoo_design import SITES
from .zoo_report import TESTS,metadata,percentile,summary
from .zoo_build import widen


class TrialTests(TestCase):
    def test_percentile(self):
        # The rank CDF calculation must agree with exhaustive sampling,
        # including ties and signed effects.
        for x in ((-2,1,3),(0,1,1,5,8),(1,)):
            stats=sorted(median(v) for v in product(x,repeat=len(x)))
            q=percentile(x)
            self.assertEqual((q["lo"],q["hi"]),
                tuple(stats[(k*len(stats)+39)//40-1] for k in (1,39)))
        self.assertEqual(percentile([5,6,4,7,3,2,1]),dict(ratio=4,lo=2,hi=6))

    def test_cell(self):
        def descriptor(n):
            return dict(width=8,xmod=0,ymod=0,shape=[1,1,n],repeats=[4,n,1],out=[4,n,n])
        c=[metadata(10,4,t,descriptor(t)) for t in (1023,1024,1025)]
        self.assertEqual([v["blocks"] for v in c],[4,1,5])
        self.assertEqual([v["vector"] for v in c],[1,4,1])
        self.assertEqual(TESTS,56)
        self.assertEqual(len(SITES),5)

    def test_direction(self):
        def classify(lo,hi,valid=1):
            vals=[dict(entry=10,batch=1,size=512,phase="model",site=-1,base="old",arm="new",
                       lo=lo,hi=hi,ratio=(lo+hi)/2,old_us=10,new_us=10,delta=0,delta_lo=-1,
                       delta_hi=1,run=r,aa=1,stable=valid) for r in (0,1,2)]
            return next(summary(vals))["direction"]
        self.assertEqual(classify(.99,1.01),"inside")
        self.assertEqual(classify(.985,1.006),"unresolved")
        self.assertEqual(classify(1.011,1.02),"slower")
        self.assertEqual(classify(.9,.95),"faster")
        self.assertEqual(classify(.9,.95,0),"unstable")

    def test_binding(self):
        code="float original; static Action bind_operator(Request q) {q.ptr<const float>(0); q.ptr<float>(1);}"
        edited=widen(code)
        self.assertEqual(edited.count("double"),2)
        self.assertTrue(edited.startswith("float original;"))
        with self.assertRaises(AssertionError):
            widen(edited)
