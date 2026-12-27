"""CPU-only tests of the K2c matched deployment design."""
import unittest

import numpy as np

from .family_assets import info,resources,sites
from .family_check import interaction
from .family_design import ARMS,ENDPOINTS,choose,expected,seed,sequence
from .family_frame import selected
from .family_report import aggregates,aggs,matched,panels,summaries


class TestClassPanel(unittest.TestCase):
    def test_fixed(self):
        records=selected()
        self.assertEqual(len(records),21)
        self.assertEqual(sum(len(sites(k)) for k in records),697)
        self.assertEqual(sum(int(info(k)["exposed"]) for k in records),138)
        self.assertEqual(len({x["family"] for x in records.values()}),11)
        self.assertEqual(len({seed(k,r) for k in records for r in range(3)}),63)
        for k,x in records.items():
            self.assertEqual(info(k)["exposed"],x["exposed"])
            self.assertTrue(resources(k))
            for r in range(3):
                for b in (1,16):
                    self.assertEqual(sorted(sequence(k,r,b)),list(range(7)))

    def test_path(self):
        aligned=dict(wmod=0,bmod=0,postmod=0)
        self.assertEqual(choose("p_mix",False),"new")
        self.assertEqual(choose("p_mix",True),"old")
        for arm in ARMS:
            self.assertEqual(expected(aligned,arm),"vector")
            self.assertEqual(expected(dict(aligned,postmod=1),arm),"two")
        self.assertEqual(expected(dict(aligned,wmod=3),"p_new"),"two")
        self.assertEqual(expected(dict(aligned,bmod=1),"p_mix"),"vector")

    def test_interaction(self):
        x={k:np.array([20,30,40]) for k in ARMS}
        for k in ARMS:
            if k.startswith("p"):
                x[k]=x[k]+100
        x["n_new"]=x["n_old"]-3
        x["p_new"]=x["p_old"]+np.array([5,4,2])
        x["p_mix"]=x["p_old"]-2
        np.testing.assert_equal(interaction(x,"pr"),[8,7,5])
        np.testing.assert_equal(interaction(x,"aa"),[0,0,0])
        np.testing.assert_equal(interaction(x,"mix"),[1,1,1])

    def test_response(self):
        config=[]
        checks=[]
        timings=[]
        deltas=[]
        for key,exp in (("g01p",1),("g01n",0)):
            case=dict(model=key,batch=1)
            config.append(dict(**case,total=5,measured=exp,positive=str(exp),arch=key))
            for a in ARMS:
                checks.append(dict(**case,arm=a,cross=1,usable=1,strict=21,n=21,examples=21,argmax=21,native_class=21))
            for r in range(3):
                for i in range(7):
                    q=dict(**case,run=r,request=i,aa_packed=1.,aa_native=1.)
                    for a,b in ENDPOINTS:
                        loss=exp and b=="p_new" and a=="p_old"
                        ratio=1.+int(loss)*(.1 if r else 0.)
                        timings.append(dict(**q,base=a,arm=b,ratio=ratio,old_us=100.,new_us=ratio*100.,delta=100*(ratio-1)))
                    for name in ("pr","aa","mix"):
                        deltas.append(dict(**q,contrast=name,delta=10*exp if name=="pr" else 0))
        m=list(summaries(config,checks,list(aggs(timings))))
        diff=list(summaries(config,checks,list(aggs(deltas,True)),True))
        result=list(panels(config,m,diff))
        self.assertEqual(result[0]["packed_direction"],"slower")
        self.assertEqual(result[0]["packed_direction5"],"slower")
        self.assertEqual(result[0]["pr_direction"],"positive")
        self.assertEqual(result[1]["packed_direction"],"inside")
        self.assertEqual(result[1]["pr_direction"],"unresolved")
        self.assertEqual(list(matched(result))[0]["difference"],10.)
        self.assertEqual(len(list(aggregates(result))),36)
