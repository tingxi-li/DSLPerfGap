"""Tests of panel separation, launch controls and independent confirmations."""
from collections import Counter
from unittest import TestCase

from . import bias_full_report as full
from .bias_panels import PANELS,check as panels
from .bounds_design import ARMS,check,data_seed,schedule
from .bounds_report import RANK,combine,contrasts,verdict,switches


def synthetic(a=125,b=125,aa=100,x=100,screen=100,cap=100):
    values=[]
    descriptions={k:dict(threads=512,registers=32,instructions="01") for k in ARMS}
    for r,m in enumerate((screen,a,b)):
        samples={k:[v]*31 for k,v in dict(old=x,aa=aa,cap=cap,new=m,reverted=x,
            duplicate=x,cap2=cap,before=m).items()}
        values.extend(t for t in contrasts(dict(index=0,run=r),descriptions,dict(cold=samples)) if t["edge"]==60314)
    return {k:combine([t for t in values if t["contrast"]==k]) for k in ("total","launch","declaration")}


class TopKLimits(TestCase):
    def test_frozen(self):
        rows=check()
        self.assertEqual(Counter(t["part"] for t in rows),dict(reported=62,rows=104,length=156,volume=50))
        self.assertEqual(sum(t["match"] for t in rows),4)
        self.assertEqual(len({data_seed(t,1) for t in rows if t["part"]=="volume"}),2)
        self.assertNotEqual(schedule("volume",1),schedule("volume",2))
        self.assertEqual(RANK,3)

    def test_adjacent(self):
        rows=[dict(**t,label="other",strict="other",edge=60314,phase="cold",ratio=1) for t in check()]
        pairs=list(switches(rows))
        self.assertEqual(len([x for x in pairs if x["panel"]=="length"]),5*17*2)
        self.assertTrue(any(t["left"]==512 and t["right"]==513 for t in pairs))

    def test_requires_two_confirmations_and_duplicate(self):
        self.assertEqual(synthetic(screen=70)["total"]["label"],"loss")
        self.assertEqual(synthetic(120,130)["total"]["label"],"other")
        self.assertEqual(synthetic(125,125,aa=104.5)["total"]["label"],"other")
        self.assertEqual(synthetic(125,125,aa=107)["total"]["label"],"unstable")
        self.assertEqual(verdict(1.20,1.20,True),"other")

    def test_abs_floor_and_decomposition(self):
        q=synthetic(8,8,x=6,aa=6,cap=6)
        self.assertEqual(q["total"]["strict"],"loss")
        self.assertEqual(q["total"]["loss2us"],0)
        q=synthetic(125,125,cap=150)
        self.assertEqual([q[t]["label"] for t in ("total","launch","declaration")],["loss","loss","gain"])

    def test_within_panel(self):
        panels()
        rows=[]
        for k,arms in PANELS.items():
            for a,b in full.PAIRS:
                if a not in arms or b not in arms:
                    continue
                for r in range(3):
                    v=0 if a=="aa" and k=="scope" else 7
                    rows.append(dict(model="x",batch=1,dtype="fp32",arm=a,base=b,run=r,panel=k,
                                     pct=v,lo=v,hi=v,old_us=100,new_us=100+v,delta=v))
        d={(t["arm"],t["base"]):t["label2"] for t in full.outcomes(rows)}
        self.assertEqual(d["new","old"],"loss")
        self.assertEqual(d["grid","new"],"loss")
        self.assertEqual(d["screen","old"],"unstable")
        self.assertEqual(d["screen","new"],"unstable")
