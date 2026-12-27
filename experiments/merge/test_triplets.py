"""Offline tests of the matched nine-point design and three-test budget."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from math import comb
from unittest import TestCase
from .triplets_design import (ALL,PANEL,construct,verify,values,input_seed,priorities,
                               launch_seed,schedule,frame,context,tag)
from .triplets_suite import stages
from .triplets_report import orders,expectation,aggregate,common,triples,subset


def nine(key=10441,idx=0,slow=(3,),alerts=(3,),fast=(4,)):
    seq=[dict(pr=key,panel=PANEL[key],domain="fresh",set=idx,value=v,size=v,stratum="b" if j==6 else "a",
              admit=0,origin=0,original=128,axis="x",index=idx*9+j,slot=j,b=64,phase="graph",center=("lower","power","upper")[j//3],
              step=j%3-1,cost=j+1.,valid=1,stable=1,status="open",loss=int(j in slow),plus2=int(j in slow),
              joint_loss=int(j in slow),alarm=int(j in alerts),gain=int(j in fast),joint_gain=int(j in fast))
         for j,v in enumerate(values(64))]
    for name,order in priorities(seq,["a"]).items():
        for j,q in enumerate(seq):
            q[name]=order.index(j)+1 if j in order else ""
    return seq


class Matched(TestCase):
    def test_grid(self):
        q=verify()
        self.assertEqual(len(q),2835)
        self.assertEqual(sum(v["reused"] for v in q),329)
        self.assertEqual(len({(t["pr"],t["params"]) for t in q}),2835)
        self.assertEqual(len(frame()),22)
        self.assertEqual({p for p in PANEL if not construct(p)[0]["fresh_sets"]},{1853})
        self.assertEqual(Counter((t["domain"],t["center"]) for t in q)[("fresh","power")],468)

    def test_assignments(self):
        for p in PANEL:
            inputs=construct(p)[4]
            fingerprints={tag(p,t) for t in inputs}
            self.assertEqual(len(fingerprints),len(inputs))
            for r in range(4):
                self.assertEqual(set(t["index"] for t in schedule(p,r)),set(range(len(inputs))))
                self.assertNotEqual(input_seed(p,r),launch_seed(p,r))
            self.assertEqual(len({input_seed(p,r) for r in range(4)}),4)

    def test_sizes(self):
        for invalid in (8,17,24,0):
            with self.assertRaises(AssertionError):
                values(invalid)
        for i in range(4,22):
            b=2**i
            self.assertEqual(values(b),tuple(c+d for c in (3*b//4,b,5*b//4) for d in (-1,0,1)))
        self.assertEqual(dict(orders(nine(),3))["symmetric"],((1,2,0),(7,8,6)))

    def test_origins(self):
        for p in PANEL:
            inventory,public=context(p)
            for x in construct(p)[3]:
                self.assertEqual(bool(x["reused"]),x["params"] in inventory)
                self.assertIn(x["origin"],[q["index"] for q in public])
                self.assertLessEqual(x["value"],x["original"])

    def test_protocol_clocks(self):
        self.assertEqual(len(stages("I",True)),4)
        self.assertEqual(len(stages("J",True)),2)
        self.assertEqual(len(stages("FW",False)),4)
        self.assertEqual(len(stages("light",True)),6)

    def test_choices(self):
        seq=nine()
        rules=dict(orders(seq,3))
        self.assertEqual(tuple(rules),ALL)
        self.assertEqual(rules["path"],((6,0,8),))
        self.assertEqual(rules["power"],((4,5,3),))
        self.assertEqual(rules["minimum"],((0,1,2),))
        self.assertEqual(rules["maximum"],((8,7,6),))
        self.assertEqual(len(list(rules["uniform"])),504)

    def test_first_alarm(self):
        seq=nine(slow=(3,),alerts=(4,3),fast=(8,))
        t=expectation(seq,((4,5,3),),"loss")
        self.assertEqual((t["coverage"],t["alarm"],t["miss"],t["located"],t["unconfirmed"]),(1,1,1,0,1))
        self.assertEqual((t["seconds"],t["tests"]),(5,1))
        t=expectation(seq,permutations(range(9),3),"loss")
        self.assertEqual(t["located"],(1-F(comb(7,3),comb(9,3)))/2)
        self.assertEqual(t["coverage"],F(1,3))

    def test_random_counts(self):
        for n in range(10):
            seq=nine(slow=range(n),alerts=range(n))
            values_=dict(orders(seq,3))
            t=expectation(seq,values_["uniform"],"loss")
            self.assertEqual(t["located"],1-F(comb(9-n,3),comb(9,3)))
            self.assertEqual(t["tests"],sum(F(comb(9-n,i),comb(9,i)) for i in range(3)))
            self.assertEqual(t["unconfirmed"],0)

    def test_random_set_then_policy(self):
        rows=nine()+nine(idx=1,slow=(1,),alerts=(1,))+nine(idx=2,slow=(),alerts=())
        comp=aggregate(list(common(rows)))
        s,=[x for x in comp if x["policy"]=="symmetric" and x["endpoint"]=="loss" and x["budget"]==3]
        self.assertEqual(s["sets"],3)
        self.assertEqual(s["eligible"],F(2,3))
        self.assertEqual(s["located"],F(1,6))
        self.assertEqual(s["power_only"],F(1,3))
        self.assertEqual(s["other_only"],F(1,6))
        self.assertEqual(s["difference"],F(1,6))

    def test_unit_effect(self):
        x,y,z=triples(nine())
        self.assertEqual((x["forward"],y["forward"],z["forward"]),(0,1,0))
        self.assertEqual(y["joint_reverse"],0)
        x,y,z=triples(nine(slow=(4,),fast=(3,5)))
        self.assertEqual(y["reverse"],1)
        sel=nine(key=1769)
        self.assertEqual(subset("light_admit","fresh",sel),[])
        self.assertEqual(subset("light","fresh",sel),sel)
