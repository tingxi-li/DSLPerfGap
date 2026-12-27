"""Offline tests of composition, cohort, tolerances and conservative decisions."""
from copy import deepcopy
from fractions import Fraction as F
from unittest import TestCase

from .unflagged_check import accepts,coherent
from .unflagged_plan import ALL,ARMS,TEXT,ARG,LOG,SCAN,DW,inputs,plan,sites,scopes
from .unflagged_report import decision,ratio,timing,verdict
from .unflagged_suite import library
from .build import RESULTS


def run(r,changed=102,old=100,duplicate=100,phase="full"):
    z=dict(phase=phase,wall_s=1,samples=dict(old=[old]*31,aa=[duplicate]*31,new=[changed]*31))
    return dict(run=r,**timing(z))


def node(n):
    return dict(kind=0,kernel=n,grid=[1,1,1],block=[32,1,1],shared=0,status=0)


class ConsumerTests(TestCase):
    def test_design(self):
        self.assertEqual((len(ALL),len({p for p,_ in ALL})),(14,8))
        self.assertEqual(sum(len(scopes(m))*4 for p,m in ALL),160)
        for p,m in ALL:
            by_run=[]
            for r in range(4):
                cases=plan(p,m,r)
                by_run.append(sorted(cases,key=lambda t:t["index"]))
                for c in cases:
                    self.assertEqual(len(sites(c)),c["sites"])
                    self.assertEqual(c["sites"]==1,p in TEXT)
                    self.assertEqual(c["batch"],len(inputs(m,r,c["batch"],c["context"])))
            self.assertTrue(all(cases==by_run[0] for cases in by_run))
            self.assertEqual(len(library(p,RESULTS)),2)

    def test_composition(self):
        z={name:{} for name in scopes("lite")}
        for a in ARMS:
            op=node("before" if a!="new" else "after")
            bg=node("layer")
            z["site"][a]=[op]
            z["local"][a]=[op,op]
            z["first"][a]=[bg,op,node("before")]
            z["full"][a]=[op,bg,op]
        self.assertEqual(coherent(z,"lite")["remaining"],1)
        for phase,k in (("first",2),("full",1),("local",1),("site",0)):
            bad=deepcopy(z)
            bad[phase]["new"][k]=node("changed")
            with self.assertRaises(AssertionError):
                coherent(bad,"lite")

    def test_numeric_rules(self):
        a=dict(aligned=True,exact=True,labels=True,finite=True,maximum=0.,relative=0.,scaled=0.,normal=0.)
        self.assertTrue(accepts(ARG,a,True))
        self.assertFalse(accepts(ARG,dict(a,exact=False),True))
        self.assertFalse(accepts(DW,dict(a,labels=False),True))
        self.assertFalse(accepts(DW,dict(a,scaled=1.00001),False))
        self.assertFalse(accepts(LOG,dict(a,normal=.0001),True))
        self.assertFalse(accepts(SCAN,dict(a,maximum=.00001),False))
        self.assertFalse(accepts(SCAN,dict(a,finite=False),True))

    def test_boundaries(self):
        for x,margin in ((F(101,100),1),(F(99,100),1),(F(6,5),None),(F(10,11),None)):
            self.assertEqual(verdict(x,x,True,margin),"open")
        self.assertEqual(verdict(F(1),F(1),True,1),"inside")
        self.assertEqual(verdict(F(98,100),F(98,100),True,1),"gain")
        self.assertEqual(verdict(F(12,10),F(13,10),False,None),"unstable")
        self.assertEqual(run(0,duplicate=101)["stable"],0)
        self.assertEqual(run(0,duplicate=105,phase="local")["stable"],1)
        self.assertEqual(run(0,old=10,duplicate=12,phase="local")["stable"],0)

    def test_three_processes(self):
        def outcome(f,g):
            return decision({},"full",True,0,[run(0,80),f,g])["label"]
        self.assertEqual(outcome(run(1),run(2)),"loss")
        self.assertEqual(outcome(run(1),run(2,100)),"open")
        self.assertEqual(outcome(run(1),run(2,duplicate=103)),"unstable")
        self.assertEqual(outcome(run(1),run(2,101.5,duplicate=100.6)),"open")
        self.assertEqual(decision({},"full",False,0,[])["label"],"invalid")
        with self.assertRaises(AssertionError):
            decision({},"full",True,0,[run(0),run(1)])
        q=ratio([100]*31,list(range(85,116)))
        self.assertEqual([q[k] for k in ("joint_lo","lo","ratio","hi","joint_hi")],
                         [F(n,100) for n in (89,95,100,105,111)])
