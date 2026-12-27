"""Compare the exact subset calculation with a separate ordered enumeration."""
from collections import defaultdict
from itertools import permutations
from math import factorial
import unittest

from .site_time import spend,assess


class SignatureTimeTests(unittest.TestCase):
    def test_all_orders(self):
        for times in ((1,3,1,5),(2,5,3,6,1),(1,2)):
            n=len(times)
            for k in (1,2,3,5,8):
                for limit in range(1,sum(times)+2):
                    expected=defaultdict(float)
                    for order in permutations(range(n)):
                        q=[]
                        used=0
                        late=0
                        for j in order[:k]:
                            if used>=limit:
                                break
                            used+=times[j]
                            if used>limit:
                                late=times[j]
                                break
                            q.append(j)
                        key=tuple(sorted(q))
                        expected[key,"p"]+=1/factorial(n)
                        expected[key,"late"]+=late/factorial(n)
                        self.assertEqual(list(spend(times,k,limit,order)),[(tuple(q),1.,late)])
                    actual={}
                    for q,p,late in spend(times,k,limit):
                        self.assertNotIn((q,"p"),actual)
                        actual[q,"p"]=p
                        actual[q,"late"]=p*late
                    self.assertEqual(set(expected),set(actual))
                    for key,value in actual.items():
                        self.assertAlmostEqual(value,expected[key])

    def test_abs_before_averaging(self):
        x=assess([1,1],[-1,1],[0,1],[1,1],0.,10,0,0,1,None)
        self.assertEqual(x["error_us"],1.)
        self.assertEqual(x["error_pp"],10.)
        self.assertEqual(x["located"],.5)
        self.assertIsNone(x["direction"])
        self.assertIsNone(x["direction_both"])

    def test_late_or_no_material(self):
        x=assess([3,4],[10,-5],[1,1],[0,0],7,100,1,0,2,2)
        self.assertEqual(x["completed"],0.)
        self.assertEqual(x["overrun"],1.)
        self.assertAlmostEqual(x["spent_s"],3.5e-9,places=16)
        self.assertEqual(x["direction"],0.)
        self.assertIsNone(x["located"])
        self.assertIsNone(x["direction_both"])
        self.assertEqual(x["alarm"],0.)
