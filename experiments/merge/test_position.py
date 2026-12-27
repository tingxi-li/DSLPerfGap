from unittest import TestCase

import numpy as np

from .position import classify, estimates, placement, predict, scaled


def constant(v):
    return np.full((3,6,11),float(v))


class Sites(TestCase):
    @staticmethod
    def setup():
        ports={k:(k,tuple(range(n))) for k,n in [("first",1),("last",1),("half",5),("all",10)]}
        ports["last"]=("last",(9,))
        vals=dict(old=100,aa=100,first=102,last=99,half=110,all=120)
        z={k:constant(v) for k,v in vals.items()}
        stats={k:dict(ratio=v/100,ratio0=v/100,stable_aa=1,valid=1,valid_screen=1)
               for k,v in vals.items()}
        return ports,z,stats

    def test_same_and_larger(self):
        ports,z,stats=self.setup()
        a,b,c,d=list(estimates(ports,z,stats))
        self.assertEqual((a["pp"],a["material"],a["common"]),(-3,"negative",0))
        self.assertEqual((b["added"],b["per_add_us"]),(4,2))
        self.assertEqual(c["delta_us"],10)
        self.assertEqual((d["pp"],d["material"]),(0,"inside"))
        f={x["source"]:x for x in predict(ports,z,stats)}
        self.assertEqual(f["first"]["worst"],0)
        self.assertEqual(f["last"]["difference"],-30)
        self.assertEqual(f["aa"]["absolute"],20)

    def test_alt(self):
        ports,z,stats=self.setup()
        z["aa"]=constant(100.75)
        f=list(estimates(ports,z,stats))[-1]
        self.assertEqual(f["old1"],0)
        self.assertLess(f["aa1"],0)
        self.assertAlmostEqual(f["aa1"],-100*.375/100.75)
        stats["last"]["valid"]=0
        self.assertEqual(next(estimates(ports,z,stats))["material"],"invalid")

    def test_no_leak(self):
        _,z,_=self.setup()
        prior=scaled(z,10,1,"first")
        z["first"][1:]=1
        z["old"][1:]=7500
        self.assertEqual(scaled(z,10,1,"first"),prior)
        self.assertEqual(classify(-1,1,1),"inside")
        self.assertEqual(classify(-1,1.3,1),"unresolved")

    def test_bad_plan(self):
        t=dict(order=list("abcd"),plan={"aa":{},"old":{},"first":{"a":"new"},
               "last":{"d":"new"},"quarter":{"a":"new"},"half":{"b":"new","d":"new"},
               "all":dict.fromkeys(list("abcd"),"new")})
        with self.assertRaises(AssertionError):
            placement("sites",t)
