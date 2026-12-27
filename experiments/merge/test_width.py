"""Small exhaustive checks of subset decisions, transitions and cutoffs."""
from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial, nextafter, prod
import random
import unittest

import numpy as np

from .width import bits, events, frontier, masks, points, products, transitions


class SubsetChecks(unittest.TestCase):
    def test_exact(self):
        center = 10/11
        data = [.125, 1.2, 1.21, 4., nextafter(center,0), center, nextafter(center,1)]
        unit = max(x.as_integer_ratio()[1] for x in data)
        values = products(data,unit)
        for k in range(len(data)+1):
            for pool in combinations(range(len(data)),k):
                p = prod(Fraction(data[j]) for j in pool)
                q = values[sum(1<<i for i in pool)]
                self.assertEqual(Fraction(q,(11*unit)**k),p)
                self.assertEqual(q <= (10*unit)**k, p <= Fraction(10,11)**k)
        with self.assertRaises(AssertionError):
            products([.125],2)

    def test_misses(self):
        ids, size, _ = masks(4)
        rule = (ids & 8) == 0
        loss, warning = bits([1,1,0,0]), bits([1,0,1,0])
        y = events(size,rule,True,(ids & loss)!=0,(ids & loss & warning)!=0)
        self.assertEqual([y[key][1] for key in ("unselected","silent","visible","missed","blocked")],
                         [1,1,1,3,1])
        # The silent confirmed row plus a different warning does not locate a loss.
        self.assertEqual([y[key][2] for key in ("unselected","silent","visible","missed","blocked")],
                         [0,1,2,3,3])
        z = events(size,rule,False,ids<0,ids<0)
        self.assertEqual((z["other_blocked"][2],z["missed"][2]),(3,0))

    def test_nested(self):
        n = 5
        meta = masks(n)
        data = [1.25,.25,.7,2.1,.85]
        avg = np.array([prod(data[j] for j in range(n) if i & (1 << j))
                        <= (10/11)**i.bit_count() for i in range(1 << n)])
        visible = (meta[0] & 1)!=0
        observed = transitions(meta,avg,visible)
        sums = {j:[0]*n for j in observed}
        for seq in permutations(range(n)):
            mask = 0
            for k,j in enumerate(seq):
                plus = mask | (1 << j)
                if avg[mask] and not avg[plus]:
                    sums["close"][k] += 1
                if not avg[mask] and avg[plus]:
                    sums["reopen"][k] += 1
                    sums["visible_reopen"][k] += int(visible[mask])
                mask = plus
        for key, counts in sums.items():
            for k,value in enumerate(counts):
                self.assertEqual(Fraction(value,factorial(n)),
                                 Fraction(observed[key][k],comb(n,k)*(n-k)))
        self.assertGreater(observed["visible_reopen"][1],0)


class Cutoffs(unittest.TestCase):
    def test_ties(self):
        scores = [(5,0),(5,3),(3,3),(2,1),(2,0)]
        self.assertEqual(list(points(scores,2)), [(0,0),(1,1),(1,2),(3,2)])
        self.assertEqual(dict(frontier(points(scores,2),[0]))[0][-2:],(0,0))
        self.assertEqual(dict(frontier(points(scores,2),[1]))[1][-2:],(2,2))
        edge = dict(frontier([(0,0),(0,2),(1,2),(3,4),(4,4)], [1]))
        self.assertEqual(edge[1][-3:],(Fraction(1,3),Fraction(8,3),2))

    def test_hull_matches_all_two_cutoff_mixtures(self):
        rng = random.Random(98441)
        for _ in range(120):
            scores = sorted([(rng.randrange(9),rng.randrange(2)) for _ in range(rng.randrange(1,30))],
                            reverse=True)
            curve = list(points(scores,1))
            caps = range(curve[-1][0]+1)
            obs = dict(frontier(curve,caps))
            for cap in caps:
                best = max(y for x,y in curve if x<=cap)
                mixtures = [Fraction(best)]
                for (a,b),(c,d) in combinations(curve,2):
                    if a<cap<c:
                        mixtures.append(b+Fraction((d-b)*(cap-a),c-a))
                self.assertEqual(obs[cap][-2:],(max(mixtures),best))


if __name__=="__main__":
    unittest.main()
