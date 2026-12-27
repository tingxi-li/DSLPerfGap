"""Regression tests for D3. CPU only."""
from itertools import chain
import unittest

from .split_grid_design import (ARMS,BLOCKS,CENTERS,GROUPS,INDEX,REPLACE,Case,assignment,
                                code,extent,plan,schedule,stride)
from .split_grid_report import (CONTRASTS,edges,effects,inc,steady,summarize,variants)


class GridTest(unittest.TestCase):
    def test_menus(self):
        self.assertEqual(len(GROUPS),39)
        self.assertEqual(sum(len(g.jobs) for g in GROUPS),825)
        self.assertEqual(len(set(ARMS)),15)
        self.assertNotEqual(schedule(0),schedule(1))
        for r in range(3):
            self.assertEqual(set(schedule(r)),set(GROUPS))

    def test_change_is_unique(self):
        x="abc "+REPLACE[0]+"\nxyz"
        self.assertEqual(code(x),"abc "+REPLACE[1]+"\nxyz")
        for t in ("",x+x,x+REPLACE[1]):
            with self.assertRaises(AssertionError):
                code(t)

    def test_schedule_full_cover(self):
        for g in GROUPS:
            for t in g.members:
                active=t.live(108)
                for arm in ARMS:
                    p=plan(t,108,arm)
                    ids=list(chain(*assignment(t,108,arm)))
                    self.assertEqual(sorted(i for i in ids if i<active),list(range(active)))
                    self.assertEqual(p["busy"]+p["empty"],p["blocks"])
                    self.assertEqual(p["longest"],(active+p["width"]-1)//p["width"])
                self.assertEqual(extent(t,108,"flat_live"),active)
                self.assertEqual(extent(t,108,"loop_live"),active)
                self.assertEqual(stride(t,108,"loop_live"),t.cap(108))
                self.assertEqual(stride(t,108,"rt_live"),1)
                self.assertEqual(plan(t,108,"rt_live")["step"],active)

    def test_extra_iteration(self):
        for n in CENTERS:
            g=INDEX[f"edge-{n}-4"]
            middle=n//256
            self.assertEqual([c.live(108) for c in g.members],[middle,middle,middle+1])
            for c in g.members:
                self.assertEqual(plan(c,108,"fixed")["per_split"],256)
            for k in ("loop","rt"):
                self.assertEqual([plan(c,108,k+str(middle))["longest"] for c in g.members],[1,1,2])
        self.assertEqual(plan(Case(8,16384,"normal"),108,"fixed")["longest"],4)
        self.assertEqual(plan(Case(1,16384,"normal"),108,"fixed")["longest"],1)

    def test_increment(self):
        data={(i,"flat"):[1,2,3] if i==0 else [11,22,13] if i==1 else [21,22,15] for i in range(3)}
        self.assertEqual(inc(data,"flat","before"),[10,20,10])
        self.assertEqual(inc(data,"flat","after"),[10,0,2])
        self.assertEqual(inc(data,"flat","excess"),[0,-20,-8])

    def test_duplicates(self):
        self.assertEqual(len(variants("new")),4)
        self.assertEqual(len(variants("repair")),2)
        self.assertEqual(len(variants("fixed_repeat")),1)
        self.assertEqual(len(variants("loop_cost_cap")),1)
        self.assertTrue(steady(dict(ratio=1.10,delta=.5)))
        self.assertTrue(steady(dict(ratio=1.02,delta=1)))
        self.assertFalse(steady(dict(ratio=.94,delta=-1)))

    def test_confirmation(self):
        g=INDEX["edge-8192-8"]
        for drift in (0,1):
            cases=[]
            changes=[]
            for r in range(3):
                data={}
                for i,k in g.jobs:
                    y=10+i+((4 if i==2 else 3) if k in ("fixed","bb") else 0)
                    if k=="aa" and i==0 and r==2:
                        y+=drift
                    data[i,k]=[y]*BLOCKS
                cases.extend(effects(r,g,data,1,108))
                changes.extend(edges(r,g,data,1,108))
            # Direct- and cross-length labels use separate paired blocks.
            z,t=summarize(cases,changes)
            self.assertEqual(len(z),3*len(CONTRASTS))
            self.assertEqual(len(t),3*(len(ARMS)+len(CONTRASTS)))
            self.assertEqual(sum(v["loss"] for v in z if v["contrast"]=="new"),3-drift)
            b,=[v for v in t if v["step"]=="excess" and v["contrast"]=="new"]
            self.assertEqual(b["delta"],1)
            self.assertEqual(b["alternatives"],4)
            self.assertEqual(b["direction"],"unstable" if drift else "unresolved")
            self.assertTrue(all(v["direction"]=="lower" for v in z if v["contrast"]=="repair" and v["stable"]))


if __name__=="__main__":
    unittest.main()
