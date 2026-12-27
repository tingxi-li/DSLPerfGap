"""Check exact finite-frame time and query calculations against enumeration."""
from itertools import permutations,product
from math import prod
from unittest import TestCase

from .fw_budgets import counts,exact_paired,pmf,random_time,timed


class BudgetAudit(TestCase):
    def test_exact_time(self):
        price=(.25,.5,1.,.5)
        truth=(0,1,0,1)
        schedules=list(permutations(range(4)))
        for flags in product((0,1),repeat=4):
            stats=random_time(flags,truth,price,(.01,.25,.26,.50,.75,1.5,2.25,5.))
            for b,obs in stats:
                all_calls=[timed(q,flags,truth,price,b) for q in schedules]
                for k,v in obs.items():
                    with self.subTest(flags=flags,b=b,k=k):
                        self.assertAlmostEqual(v,sum(t[k] for t in all_calls)/len(schedules))

    def test_setup_precedes_time(self):
        z=timed([1,0],[1,1],[1,1],[.25,.25],.5,[.25,.50])
        self.assertEqual((z["ready"],z["over"],z["starts"],z["seconds"],z["within"]),(0,1,0,.75,.25))
        z=timed([0],[1],[1],[.25],.5,[.25])
        self.assertEqual((z["alarm"],z["located"],z["over"]),(1,1,0))

    def test_convolution(self):
        p=(counts(16,2,2),counts(16,3,2),counts(16,8,2),0.,1.)
        observed=pmf(p)
        for k in range(6):
            expected=sum(prod(z if v else 1-z for v,z in zip(flags,p))
                         for flags in product((0,1),repeat=5) if sum(flags)==k)
            self.assertAlmostEqual(expected,float(observed[k]))
        self.assertEqual(exact_paired(0,0),1.)
        self.assertEqual(exact_paired(6,0),.03125)
