"""Timing and decision tests run without CUDA or model access."""
from fractions import Fraction as F
from unittest import TestCase

from .light_clock_design import ARMS,CONDITIONS,PRS,READOUTS,inputs,order,plan
from .light_clock_report import change,label,measure,decision,rollup
from .light_clock_suite import timing


def sample(p=1675,r=0,i=7):
    values=dict(old=100,aa=100,new=140,pool=120,bound=64,
                g_old=75,g_aa=75,g_new=30)
    data={}
    for k in READOUTS:
        data[k]={a:[x-(5 if "return" in k else 0) for _ in range(31)] for a,x in values.items()}
    return dict(kind="time",samples=data,pending={a:[True]*31 for a in ARMS},blocks=31,cycles=3645000,
                order=[[list(v) for v in group] for group in order(p,r,i)],wall_s=1.)


def compare(mode,name,data):
    rows=[]
    for r in range(3):
        rows.extend(dict(run=r,**u) for u in measure(data,mode) if u["test"]==name)
    return decision(mode,name,True,rows)


class MatchedClocks(TestCase):
    def test_sampling(self):
        self.assertEqual(sum(len(plan(p,0)) for p in PRS),141)
        self.assertEqual(len({inputs(p,r) for p in PRS for r in range(4)}),8)
        for p in PRS:
            seq=order(p,0,0)
            self.assertEqual(len(seq),31)
            for block in seq:
                self.assertEqual(sorted(k for k,v in block),sorted(CONDITIONS))
                for k,v in block:
                    self.assertEqual(sorted(v),sorted(ARMS))
            a=sample(p)
            timing(a,p,0,7)
            a["samples"]["return"]["aa"][1]=200
            with self.assertRaises(AssertionError):
                timing(a,p,0,7)

    def test_coverage(self):
        q=change([100]*31,list(range(85,116)))
        self.assertEqual([q[k] for k in ("joint_lo","lo","ratio","hi","joint_hi")],
                         [F(n,100) for n in (87,95,100,105,113)])
        s=sample()
        for name,target in (("new","loss"),("graph","gain"),("bound","gain"),("pool","open"),
                            ("buffers","gain"),("prepare","gain")):
            self.assertEqual(compare("wall",name,s)["label"],target)
        self.assertEqual(decision("lead","new",False,[])["label"],"invalid")

    def test_strict(self):
        self.assertEqual(label("new",F(6,5),F(6,5),3,4),"open")
        self.assertEqual(label("buffers",F(90,100),F(95,100),-4,-3),"open")
        self.assertEqual(label("buffers",F(90,100),F(94,100),-4,-2),"open")
        self.assertEqual(label("prepare",F(106,100),F(121,100),2,5),"open")
        self.assertEqual(label("prepare",F(106,100),F(121,100),3,5),"loss")

    def test_late_separate_from_instability(self):
        s=sample()
        s["pending"]["g_aa"][0]=False
        self.assertEqual(compare("lead","new",s)["label"],"late")
        self.assertEqual(compare("wall","new",s)["label"],"loss")
        s["samples"]["wall"]["g_aa"]=[85]*31
        self.assertEqual(compare("wall","graph",s)["label"],"unstable")
        self.assertEqual(compare("wall","new",s)["label"],"loss")
        s["samples"]["wall"]["aa"]=[105]*31
        s["samples"]["wall"]["new"]=[121]*31
        self.assertEqual(compare("wall","new",s)["label"],"open")
        self.assertTrue(all(not v["n"] and v["ratio"]=="" for v in rollup([])))
