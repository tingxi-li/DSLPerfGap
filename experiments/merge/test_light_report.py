"""Exercise the whole new reporting path with artificial labels, without a GPU."""
from unittest import TestCase
from unittest.mock import patch
from collections import Counter
from functools import partial
import copy

from . import light_design as d, light_report as rep, light_decisions as dec
from . import neighbors_budget as menu


def fixture():
    tasks=d.check()
    stats=[]
    fake=[]
    cache={y:dec.measure(dict(samples={"old":[10]*31,"aa":[10]*31,"new":[y]*31})) for y in (6,10,13)}
    for t in tasks:
        p=t["pr"]
        idx=t["index"]
        pub=t["source"]=="public"
        if pub and p in (1675,1676,1853,1854):
            fake.append(dict(pr=p,index=idx,author_old=2,author_new=1,author_speed=2))
        for phase in d.DIRECTIONS:
            for r in range(3):
                val=6 if pub or phase=="eager" else 13 if idx%5==1 else 10
                if p==1769 and pub and r==0:
                    val=13
                if p==1854 and not pub:
                    val=6
                entry=dict(pr=p,index=idx,phase=phase,run=r,valid=1,cost=.02,**cache[val])
                for arm in ("old","new"):
                    for key in ("launches","names","config","geometry"):
                        entry[arm+"_"+key]=1
                stats.append(entry)
    return tasks,stats,fake


class LightReport(TestCase):
    def test_geometry(self):
        a=dict(kind=0,status=0,grid=[1024,1,1],block=[128,1,1],kernel="one",shared=0)
        b=dict(kind=0,status=0,grid=[4,1,1],block=[32,1,1],kernel="two",shared=32)
        r=dict(nodes=dict(old=[a,b],aa=[b,a],new=[b]),pack=10,packed=dict(old=20,aa=20,new=10))
        self.assertEqual(rep.profile(r,1675)["old_launches"],2)
        h=copy.deepcopy(r)
        h["nodes"]["aa"]=[a,a]
        with self.assertRaises(AssertionError):
            rep.profile(h,1675)

    def test_complete(self):
        rep.check_source()
        with patch.object(menu,"timed",partial(menu.timed,trials=20)),patch.object(menu,"TRIALS",20):
            out=rep.analyze(*fixture())
        self.assertEqual(len(out["modes"]),408*3)
        self.assertEqual(len(out["inputs"]),408*3)
        self.assertEqual(sum(q["reversed"] for q in out["modes"] if q["pr"]==1854),0)
        self.assertGreater(sum(t["reversed"] for t in out["modes"] if t["pr"]==1853),0)
        rows=[t for t in out["budgets"] if t["sample"]=="paired" and t["kind"]=="count" and t["limit"]==2]
        self.assertEqual(len(rows),8)
        self.assertEqual({int(t["admitted"]) for t in rows},{4})
        self.assertEqual({int(t["harm"]) for t in rows},{3})
        totals=Counter(t["phase"] for t in out["panels"])
        self.assertEqual(set(totals.values()),{6})
        for t in out["panels"]:
            self.assertEqual(t["admit"],int(t["pr"]!=1769))
            self.assertLessEqual(t["unit_reversal"],t["target_reversal"])
            self.assertLessEqual(t["target_reversal"],t["link_reversal"])
            self.assertEqual(t["n"],t["control_n"]+t["integer_n"])

    def test_admission_empty(self):
        dummy=dict(n=1,sample="approximate",kind="count",limit=2,policy="unit",pr=1846,admit=0,draws=0)
        x,=rep.overall([dummy])
        self.assertEqual((x["admitted"],x["mean_s"],x["harm"]),(0,"",0))
