from unittest import TestCase

from .check_consumers import rank
from .pd_rank_design import ORDERS,PREP,schedule,settings,values
from .pd_rank_report import FAMILY,RANK,block,effects,label,totals


class TestRank(TestCase):
    def test_dims(self):
        grid=settings()
        self.assertEqual(len(grid),69)
        self.assertEqual(sum(t["reported"] for t in grid),3)
        self.assertEqual(len({tuple(t["index"] for t in schedule(i)) for i in range(4)}),4)
        self.assertEqual(rank(31,FAMILY),RANK)
        self.assertEqual(RANK,5)

    def test_order(self):
        for n in (1023,104903,151936):
            for r in range(4):
                x,y,h=values(n,8,r)
                x2,y2,h2=values(n,256,r)
                self.assertEqual(h["x"],h2["x"])
                self.assertEqual(y["a"].tolist(),y2["a"][:8].tolist())
                self.assertEqual(x[y["a"]].tolist(),list(range(n,n-8,-1)))
                self.assertEqual(x2.tolist(),x.tolist())

    def test_deadbands(self):
        self.assertEqual(label(.99,1.02,1),"bounded")
        self.assertEqual(label(.99,1.1,1),"unresolved")
        self.assertEqual(label(1.2,1.5,1),"unresolved")
        self.assertEqual(label(2,2,0),"unstable")
        self.assertEqual(label(1/1.10,1/1.10,1),"unresolved")

    def test_versions(self):
        meta,runs=[],[]
        for r in range(3):
            for t in settings():
                y=dict(t,valid=1,x=str(r),matrix="m",vector="v",run=r)
                meta.append(y)
                samples={k:[10.]*31 for k in ORDERS}
                samples["new"]=[5.]*31 if t["reported"] else [15.]*31
                for mode in PREP:
                    runs.extend(block(y,mode,samples))
        q=list(effects(meta,runs))
        self.assertEqual(len(q),414)
        groups=list(totals(q))
        self.assertEqual(len(groups),30)
        for g in groups:
            if g["comparison"]=="vector" and g["subset"]=="all":
                self.assertEqual(g["faster"],3)
                self.assertEqual(g["slower"],66)
            elif g["comparison"]!="vector":
                self.assertEqual(g["strict_bounded"],g["cases"])
        meta[0]["valid"]=0
        self.assertEqual(sum(t["label"]=="invalid" for t in effects(meta,runs)),6)
