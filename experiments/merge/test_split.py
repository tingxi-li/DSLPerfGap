"""Offline checks for the factorial contrasts and thread assignment."""
import unittest
from collections import Counter

from .split import grid
from .split_report import factorial,classify


class SplitTests(unittest.TestCase):
    def test_assignment(self):
        grid0=grid()
        self.assertEqual(len({tuple(x.values()) for x in grid0}),42)
        on=0
        for x in grid0:
            h=x["h"]
            if x["offset"] or h%16:
                continue
            on+=1
            vectors=h//16
            block=min(h,256)
            def walk(stripe):
                return [(tid,i+vectors*j if stripe else i*16+j)
                        for tid in range(block) for i in range(tid,vectors,block) for j in range(16)]
            a,b=walk(False),walk(True)
            self.assertEqual(Counter(i for i,_ in a),Counter(i for i,_ in b))
            for v in (a,b):
                self.assertEqual(sorted(k for _,k in v),list(range(h)))
        self.assertEqual(on,24)

    def test_interaction(self):
        v=dict(old=[100,200,10],read=[140,250,12],write=[110,210,11],new=[150,260,13])
        self.assertEqual(factorial(v)["interaction_pp"],0)
        v["new"]=[160,280,14]
        self.assertEqual(factorial(v)["interaction_pp"],10.)

    def test_confirmation(self):
        z=[dict(run=i,valid=1,stable=1,lo=1.21,hi=1.24,old_us=20,new_us=24.4,ratio=1.22) for i in range(3)]
        self.assertEqual(classify(z)["harm"],1)
        z[0]["lo"]=1.
        self.assertEqual(classify(z)["harm"],1)
        z[1]["lo"]=1.20
        self.assertEqual(classify(z)["harm"],0)
        z[2]["stable"]=0
        self.assertEqual(classify(z)["valid"],0)
