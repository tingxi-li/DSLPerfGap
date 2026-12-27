"""All cases including the pre-specified held widths, with synthetic times."""
from itertools import product
from unittest import TestCase

from .unit_dispatch_build import RMS,TOP,TARGETS
from .unit_dispatch_design import (ARMS,path,pairs,verify,PREP,settings,data_seed,order,captured)
from .unit_dispatch_report import block,compare,effect,counts,verdict


def schedule(t,phase,aa=100,copy=None,split=150):
    rates={"old":100,"v8":70,"v4":82,"split":split,"c1":132,"c2":80,"c5":94}
    byarm={a:rates[path(t,a)] for a in ARMS[t["pr"]]}
    byarm["aa"]=aa
    if copy is not None: byarm["copy"]=copy
    return {"phase":phase,"samples":{"edit_"+a:[y]*31 for a,y in byarm.items()}}


def effects(t,phase="cold",**kwargs):
    runs=[list(block(t,r,schedule(t,phase,**kwargs))) for r in range(3)]
    return {k:effect(t,phase,k,[u[i] for u in runs],True) for i,k in enumerate(pairs(t))}


class UnitTests(TestCase):
    def test_settings(self):
        self.assertEqual(len(verify()),128)
        for p in TARGETS:
            self.assertEqual(len({tuple(q["index"] for q in order(p,r)) for r in range(4)}),4)
            for q in settings(p):
                vals=[t for t in settings(p) if t["group"]==q["group"]]
                self.assertEqual(len({data_seed(t,1) for t in vals}),1)
                self.assertEqual(len({data_seed(q,r) for r in range(4)}),4)

    def test_modes(self):
        q=dict(pr=RMS,m=1024,n=32768)
        self.assertEqual([path(q,a) for a in ARMS[RMS]],["old","old","v8","v8","v4","split","v4","split"])
        self.assertEqual(path(dict(q,n=32760),"new"),"v4")
        self.assertEqual(path(dict(q,n=32772),"new"),"v4")
        self.assertEqual(path(dict(q,n=32769),"new"),"split")
        self.assertEqual(path(dict(q,m=1025,n=65536),"new"),"v4")
        for k,want in zip([8,9,10,11],["c1","c1","c2","c2"]):
            self.assertEqual(path(dict(pr=TOP,k=k),"new"),want)

    def test_edges(self):
        cells=[v for t,mode in product(verify(),PREP) for v in effects(t,mode).values()]
        self.assertEqual(len(cells),2112)
        pairs=list(compare(cells))
        sizes=list(counts(pairs))
        self.assertEqual((len(pairs),len(sizes)),(104,14))
        for row in sizes:
            if row["topic"]=="predict":
                self.assertEqual(row["complete"],8 if row["pr"]==TOP else 4)
                self.assertEqual(row["joint_complete"],row["complete"])

    def test_copies(self):
        t,= [q for q in settings(RMS) if q["index"]==1]
        table=effects(t)
        self.assertEqual(table["native"]["control1"],1)
        self.assertEqual(table["native"]["ratio1"],.7)
        self.assertEqual(table["copy"]["ratio1"],1)
        self.assertEqual(table["alias1"]["ratio1"],1)
        self.assertEqual(effects(t,aa=106)["native"]["label"],"unstable")
        self.assertEqual(effects(t,copy=120)["copy"]["label"],"loss")
        self.assertEqual(effects(t,split=120)["fallback"]["label"],"open")

    def test_verdict(self):
        self.assertEqual(verdict(True,True,1.20,1.3),"open")
        self.assertEqual(verdict(True,True,.8,10/11),"open")
        self.assertEqual(verdict(True,True,.94,1.04),"inside")
        self.assertEqual(verdict(True,True,.94,1.1),"open")
        self.assertEqual(verdict(False,False,None,None),"invalid")

    def test_routes_from_kernel_names(self):
        t=dict(pr=TOP,k=9)
        def node(a):
            name="old" if a in ("old","aa") else "KeMatrixTopKIfLi"+path(t,a)[1]+"ELi512E"
            return [dict(kind=0,status=0,kernel=name,grid=[1,1,1],block=[512,1,1],shared=0)]
        sig={a:node(a) for a in ARMS[TOP]}
        self.assertEqual(len(captured(t,sig)),4)
        sig["copy"][0]["kernel"]="KeMatrixTopKIfLi2ELi512E"
        self.assertRaises(AssertionError,captured,t,sig)
