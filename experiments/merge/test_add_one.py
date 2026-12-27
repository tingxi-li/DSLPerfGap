"""Compare exact permutation counting with independent small-list oracles."""
from itertools import permutations
from math import factorial,prod
from random import Random
import unittest

from .add_one import decisions,edges,firsts,positions,witness


def brute(n,flags):
    first=[0]*n
    for seq in permutations(range(n)):
        s=0
        for k,j in enumerate(seq):
            if (1<<j)&flags[s]:
                first[k]+=1
                break
            s|=1<<j
    return first


class Adjacent(unittest.TestCase):
    def test_recovery_can_repeat(self):
        # Both a recovery after 2 and a recovery after 4 tests, one vote per order.
        out=[0]*16
        out[1]=2
        out[7]=8
        self.assertEqual(firsts(4,out),[0,2,0,5])
        self.assertEqual(firsts(4,out),brute(4,out))
        self.assertEqual(firsts(4,[15^m for m in range(16)]),[24,0,0,0])
        self.assertEqual(firsts(4,[0]*16),[0]*4)
        with self.assertRaises(AssertionError):
            firsts(2,[0,1,0,0])

    def test_small_menus(self):
        rng=Random(119)
        for n in range(1,8):
            size=2**n
            for _ in range(4):
                v=[rng.randrange(2) for m in range(size)]
                pair=([not x for x in v],v)
                z=rng.randrange(size)
                strict=z&rng.randrange(size)
                counts,out=edges(n,v,pair,pair,z,strict)
                self.assertEqual(out[0],out[1])
                for flags,signal in zip(out,[z,z,strict]):
                    for i,a in enumerate(v):
                        valid={j for j in range(n) if not i&(1<<j) and i&signal and not a and v[i|(1<<j)]}
                        self.assertEqual(list(positions(flags[i])),sorted(valid))
                    self.assertEqual(firsts(n,flags),brute(n,flags))
                    self.assertLessEqual(sum(firsts(n,flags)),factorial(n))
                self.assertEqual(sum(t["add_pass"] for t in counts),
                                 sum(not v[i] and v[i+2**j] and 1 for j in range(n)
                                     for i in range(size) if not i&2**j))

    def test_decisions_exact(self):
        rows=[dict(p0_old_med=r,p0_old_time=a,p0_new_time=b)
              for r,a,b in [(0.5,11,10),(2.,2,3),(.25,30,10),(1.,10,10)]]
        g=decisions(rows,1,"G","p0_old")
        t=decisions(rows,1,"T","p0_old")
        self.assertTrue(t[0])
        self.assertNotEqual(t,g)
        for i in range(8):
            w=[rows[0]]+[rows[j+1] for j in positions(i)]
            self.assertEqual(g[i],prod(x["p0_old_med"] for x in w)<=(10/11)**len(w))
            self.assertEqual(t[i],sum(10*x["p0_old_time"]-11*x["p0_new_time"] for x in w)>=0)

    def test_witness_tie(self):
        def point(i):
            r=dict(index=i,alarm=True,loss=True,strict=True,p0_old_med=1.)
            for proc in (1,2):
                for arm in ("old","aa"):
                    for tag in ("med","lower","upper"):
                        r[f"p{proc}_{arm}_{tag}"]=1.
            return r
        out=[0]*16
        out[6]=1
        out[9]=6
        result=witness([point(0)],[point(i) for i in range(1,5)],"G",out,True)
        self.assertEqual((result["before_ids"],result["added"]),("1|4",2))
