"""Same-site matching and sensitivity rules on the later PRs."""
from collections import Counter
import unittest

from .later_contexts import menu
from .later_transfer import (category,decision,describe,readings,summarize)


def artificial(old=100,aa=100,first=100,new=125,site=7.5):
    records=[]
    for r in (0,1,2):
        small=[(0,dict(old=[12]*31,aa=[12]*31,new=[site]*31))]
        full=[(i,dict(old=[old]*15,aa=[aa]*15,first=[first]*15,new=[new]*15)) for i in (0,1,2)]
        for g,kind in ((small,"local"),(full,"model")):
            records.extend(dict(**v,run=r) for v in readings(g,kind))
    return describe(records)


class LaterTransfer(unittest.TestCase):
    def test_count(self):
        v=menu()
        self.assertEqual(Counter(z.pr for z in v),{11053:32,107287:48,46170:20,122970:76,
                                                 144679:76,43354:4,3465:36,3510:22})
        self.assertEqual(sum(t.sites==1 for t in v),26)
        self.assertTrue(all(t.active or t.study=="backend" for t in v))

    def test_nonadditive(self):
        # Compute all minus first within each block before taking its median.
        v=[(0,dict(old=[10,10,10],first=[10,30,11],new=[11,12,30]))]
        a,b,e=[summarize(v,"old",k) for k in ("one","full","extra")]
        self.assertAlmostEqual(e["ratio"],10)
        v[0][1]["first"]=[11,30,10]
        e=summarize(v,"old","extra")
        self.assertAlmostEqual(e["ratio"],0)
        self.assertNotAlmostEqual(e["ratio"],100*(b["ratio"]-a["ratio"]))

    def test_three_scopes(self):
        u=artificial()
        self.assertTrue(u["stable"])
        d=decision(u,"primary")
        self.assertEqual((d["diluted"],d["accumulated"],d["local_to_all"],d["reversed"]),(1,1,1,0))
        d=decision(artificial(first=93),"primary")
        self.assertEqual((d["diluted"],d["accumulated"],d["reversed"]),(0,0,1))
        d=decision(artificial(first=110),"primary")
        self.assertEqual((d["accumulated"],d["growth_loss"]),(0,1))
        d=decision(artificial(site=10.7),"floor")
        self.assertEqual((d["local"],d["diluted"]),("other",0))
        self.assertFalse(artificial(aa=103)["model_stable"])

    def test_both_denominators(self):
        z=artificial(aa=99.5,first=100.9,new=101.45)
        self.assertTrue(z["stable"])
        self.assertEqual(decision(z,"primary")["one"],"unresolved")
        self.assertEqual(decision(z,"margin2")["one"],"inside")
        self.assertEqual(category(.99,1.01,.01),"inside")
        self.assertFalse(decision(z,"primary")["diluted"])
