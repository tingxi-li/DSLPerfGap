"""Selection is over distinct sizes within a change, never over devices."""
import unittest
from .anchors import estimate,local,score,summarize


def point(first,later=None,report=None):
    return dict(ratio0=first,ratio1=first if later is None else later,
                ratio2=first,report=report or {})


class Anchor(unittest.TestCase):
    def test_panel_gate(self):
        g=score([point(.50),point(1.21)])
        self.assertGreater(g["first"],1.25)
        self.assertEqual(local(g,1.10,0),0)
        a=score([point(.50),point(1.20,1.21)])
        self.assertEqual(local(a,1.10,0),1)
        self.assertEqual(local(a,1.10,1),0)

    def test_distinct(self):
        data=[point(.6,report={"d":1.4,"e":1.3}),point(.8,report={"d":2.2,"e":1.02}),
              point(1.3,report={"d":2.4,"e":.5})]
        rows={(z["joint"],z["k"]):z for k in (1,2,3) for z in estimate(data,k)
              if z["cut"]==1.10 and z["repeat"]==0}
        self.assertAlmostEqual(rows[1,1]["p"],1/3)
        self.assertAlmostEqual(rows[0,1]["p"],2/3)
        self.assertAlmostEqual(rows[1,2]["p"],1/3)
        self.assertAlmostEqual(rows[0,3]["p"],0)
        self.assertFalse(any(z["joint"] for z in estimate([point(.8)],1)))

    def test_same_subset(self):
        data=[point(.75,1.08),point(.85),point(.4)]
        direct={z["repeat"]:z["pass_count"] for z in estimate(data,1) if z["cut"]==1.1}
        self.assertEqual(direct,{0:3,1:2})
        rows=[dict(**z,url=str(j),budget=1,exact=0,alternatives=0,harm=1,plus2=0,chosen=1,full=1)
              for j in range(2) for z in estimate(data,1) if z["cut"]==1.1 and z["repeat"]]
        measures,dist=summarize(rows)
        y=next(a for a in measures if a["outcome"]=="confirmed")
        self.assertAlmostEqual(y["mean"],4/3)
        self.assertEqual((y["minimum"],y["maximum"],y["varies"]),(0,2,2))
        self.assertAlmostEqual(next(t["p"] for t in dist if t["outcome"]=="confirmed" and t["n"]==2),4/9)
