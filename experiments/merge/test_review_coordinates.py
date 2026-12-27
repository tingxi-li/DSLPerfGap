"""A comparison has to edit exactly one explicit scalar or category."""
import json
import unittest
from collections import Counter
from .review_coordinates import plans,normalized,bounds,edge


class LaterCoordinates(unittest.TestCase):
    def test_plan(self):
        menu=list(plans())
        self.assertEqual(Counter(x["frame"] for x in menu),{k:n*17 for k,n in zip("IJKLM",[9,20,8,7,8])})
        self.assertEqual(Counter(x["url"] for x in menu if x["dev"]),{x["url"]:1 for x in menu})
        names={x["op"]:set(json.loads(x["parameters"])) for x in menu}
        for task,key in [("getrows","rows"),("norm","opt"),("expert","k"),("slice","extent"),
                         ("scatter_elements","bytes"),("triangle","inplace"),("repeat","total")]:
            self.assertIn(key,names[task])

    def test_no_derived_coordinates(self):
        def pair(x,y):
            return normalized(dict(shape=x,layout="dense"),dict(shape=y,layout="dense"))
        self.assertEqual(pair([64,128],[64,129])["adjacent"],1)
        self.assertEqual(pair([64,128],[1,64,128])["single"],0)
        self.assertEqual(pair([64,128],[128,64])["single"],0)
        self.assertEqual(normalized(dict(xoff=1,boff=1),dict(xoff=0,boff=0))["single"],0)
        self.assertEqual(normalized(dict(k=16),dict(k=17))["adjacent"],0)
        self.assertEqual(normalized(dict(values="equal"),dict(values="front"))["dimension"],"distribution")

    def test_rank_coverage(self):
        pivot=bounds(dict(old=[1.]*31,new=list(range(1,32))),dict(ratio=16,lo=5,hi=27,delta=15))
        self.assertEqual((pivot["low"],pivot["high"]),(4,28))
        with self.assertRaises(AssertionError):
            bounds(dict(old=[1.]*31,new=list(range(1,32))),dict(ratio=16,lo=3,hi=29,delta=15))

    def test_orientation_and_threshold(self):
        def case(i,ratio):
            u=dict(index=i,dev=0,stratum="s",parameters=json.dumps(dict(shape=[4096+i])),
                   gain=int(ratio<1/1.1),strict_gain=int(ratio<1/1.1),loss=int(ratio>1.2),
                   strict_loss=int(ratio>1.2))
            for r in ("1","2"):
                for key in ("lo","hi","low","high","ratio"):
                    u[key+r]=ratio
                u["delta"+r]=(ratio-1)*5
            return u
        # Both endpoints separate, but the exact cutoff does not certify a gain.
        self.assertEqual(edge(case(0,1/1.1),case(1,1.5))["stable_reversal"],0)
        reversal=edge(case(0,.80),case(1,1.32))
        self.assertEqual((reversal["stable_reversal"],reversal["material"]),(1,0))
        self.assertEqual(edge(case(0,.80),case(1,1.55))["material"],1)
        self.assertEqual(edge(case(0,.40),case(1,.70))["both_stable_gain"],1)
