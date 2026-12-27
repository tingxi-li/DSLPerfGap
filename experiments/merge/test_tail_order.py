from itertools import product
from unittest import TestCase

import numpy as np
from .tail_order_design import KS,ORDERS,WIDTHS,cases,check,inputs,insertions,permutation
from .tail_order_check import verify_inputs
from .tail_order_report import RANK,events,classify,label
from .vtrace_pairs import factors,state,estimate


class TailTests(TestCase):
    def test_grid(self):
        check()
        self.assertEqual(RANK,3)
        self.assertEqual({t["pr"] for t in cases() if t["m"]==2},{40941})
        self.assertEqual({t["k"] for t in cases() if t["pr"]==40941 and t["m"]==1},
                         set(range(1,65))|{128,256})

    def test_order(self):
        for n,r in product(WIDTHS,range(4)):
            idx=permutation(n,r)
            self.assertEqual(len(set(idx.values())),4)
            for key,seq in idx.items():
                self.assertEqual(seq[-1],n//1024-1)
                self.assertEqual(sorted(seq),list(range(n//1024)))
            _,k,v=verify_inputs(1,n,r)
            self.assertEqual(v.max(),float(n))
            self.assertEqual(k.min(),n-256)

    def test_source_scan(self):
        # Independently simulate the initial list update on actual values.
        for n in (8192,32768):
            bank=inputs(1,n,0)
            for code,k,lane in product(ORDERS,(1,3,5,9,128),(0,1,127,255)):
                queue=[]
                hits=0
                for v in bank[code][0,lane::256]:
                    if len(queue)<min(k,5) or v>min(queue):
                        queue.append(v)
                        queue=sorted(queue,reverse=True)[:min(k,5)]
                        hits+=1
                self.assertEqual(insertions(n,k,code,0),hits)

    def test_ratios(self):
        q={v+"_"+a:[(4 if v=="rise" else 1)*(2 if a=="new" else 1)]*31
           for v,a in product(ORDERS,("old","new","aa"))}
        def compile_all():
            return [z for r in range(3) for z in events(dict(index=1,run=r),"cold",q)]
        rec=compile_all()
        def selected(kind):
            return [t for t in rec if t["order"]=="fall" and t["test"]==kind]
        self.assertEqual(len(rec),69)
        self.assertEqual(classify(selected("version"),"version")["label"],"loss")
        self.assertEqual(classify(selected("relative"),"relative")["label"],"bounded")
        q["rise_aa"]=[50]*31
        rec=compile_all()
        self.assertEqual(classify(selected("relative"),"relative")["label"],"unstable")
        self.assertEqual(label("version",True,1.2,1.25),"other")
        self.assertEqual(label("relative",True,1.1,1.3),"unresolved")


class ActivationTests(TestCase):
    def test_factors(self):
        a=dict(old=[2]*31,aa=[2]*31,new=[4]*31)
        b=dict(old=[3]*31,aa=[3]*31,new=[4]*31)
        t=dict(factors(a,b))
        self.assertEqual(t["change"]["ratio"],1.5)
        self.assertEqual(t["new"]["ratio"],1.)
        self.assertEqual(t["old"]["ratio"],2/3)
        self.assertEqual(t["alternate"],t["change"])

    def test_limits(self):
        self.assertEqual(state(False,False,None,None,5),"invalid")
        self.assertEqual(state(True,False,.99,1.,10),"unstable")
        self.assertEqual(state(True,True,1.1,2.,10),"unresolved")
        self.assertEqual(state(True,True,1.,1.1,20),"bounded")
        t=[dict(run=r,valid=0) for r in range(3)]
        self.assertEqual(estimate(t,"old")["label10"],"invalid")

    def test_second_implementation(self):
        from .check_consumers import between
        rng=np.random.default_rng(131)
        for scale in (.5,1.,1.12,2.):
            x={}
            y={}
            for r in range(3):
                x[r]={arm:[round(float(q),6) for q in rng.uniform(.94,1.06,31)*(scale if arm=="new" else 1)]
                      for arm in ("old","aa","new")}
                y[r]={arm:[round(float(q),6) for q in rng.uniform(.94,1.06,31)] for arm in x[r]}
            z=[dict(run=r,stable=1,valid=1,
                    **{name+"_"+key:v for name,values in factors(x[r],y[r]) for key,v in values.items()})
               for r in x]
            for target in ("old","new","change"):
                expected=estimate(z,target)
                got=between(x,y,target,(5,10,20),exact_edge=True)
                for k,v in got.items():
                    if isinstance(v,float):
                        self.assertAlmostEqual(v,expected[k],places=13)
                    else:
                        self.assertEqual(v,expected[k])
        self.assertEqual(between({},y,"change",(5,))["label5"],"invalid")
