from collections import Counter
from itertools import combinations
from math import comb
from unittest import TestCase

from .shift_budget import cross,joint,mass,point


def sample(values):
    return [dict(site=i,delta=x,work=i+2,mask=i%2==1) for i,x in enumerate(values)]


class TestDraws(TestCase):
    def test_integer_dp(self):
        for values in ([1,2,2,2,-1,0],[-8,0,1,6],[0]*9):
            for a in range(1,len(values)+1):
                v=mass(values,a)
                self.assertEqual(v.total(),comb(len(values),a))
                self.assertEqual(v,Counter(map(sum,combinations(values,a))))
        self.assertEqual(cross({-1:2,1:3},{3:4,5:1}),{2:8,4:14,6:3})

    def test_alternating(self):
        groups=[sample([0,3,0,3,0,3])]
        self.assertEqual(joint(groups,"role",True),joint(groups,"first",True))
        self.assertEqual(joint(groups,"last",True)[3],Counter({9:1}))
        self.assertEqual(joint(groups,"shape",True)[3],Counter({9:9,18:3,0:3}))
        self.assertEqual(joint(groups,"global",True)[3],Counter({18:9,36:3,0:3}))
        groups[0].sort(key=lambda x:x["mask"])
        with self.assertRaises(AssertionError):
            joint(groups,"role",True)

    def test_error_before_mean(self):
        t=point(dict(old_us=100,delta=0),Counter({-2000000:1,2000000:1}),1)
        self.assertEqual((t["mean_pp"],t["mae"],t["alarm"]),(0,2,.5))
        t=point(dict(old_us=100,delta=1),Counter({1000000:1}),1)
        self.assertEqual((t["mae"],t["alarm"]),(0,0))
