"""Tests for linkage denominators, cutoffs and paired incremental effects."""
import unittest

from .transfer import (choose, classify, incremental, local_result, matched,
                       threshold)


class LinkageTests(unittest.TestCase):
    def test_dilution_can_accumulate(self):
        hit=classify("slower","inside","slower",1.1,2)
        self.assertTrue(hit["diluted"] and hit["accumulated"] and hit["aligned"])
        self.assertFalse(hit["reversed"] or hit["diluted_all"])
        self.assertFalse(classify("faster","inside","faster",-2,-1)["accumulated"])
        self.assertFalse(classify("faster","unresolved","faster",-2,-1.1)["accumulated"])
        with self.assertRaises(AssertionError):
            classify("faster","invalid","slower",2,3)

    def test_flip(self):
        hit=classify("other","faster","slower",2,4)
        self.assertTrue(hit["reversed"])
        self.assertFalse(hit["local_to_all"])
        x=classify("faster","inside","slower",1.1,3)
        self.assertFalse(x["reversed"] or x["aligned"])
        self.assertTrue(x["local_to_all"] and x["accumulated_loss"])

    def test_thresholds(self):
        self.assertEqual(threshold(1.2,1.6),"other")
        self.assertEqual(threshold(.89,1/1.1),"other")
        self.assertEqual(threshold(1.201,1.6),"slower")
        self.assertEqual(threshold(.85,.90),"faster")
        arm=dict(lower=1.27,upper=1.4,delta=2.4,delta1=2.3,delta2=2.5,valid=True,
                 valid_screen=True,ratio=1.3,old_us=8)
        a=local_result(dict(new=arm))
        self.assertEqual(a["local2"],"slower")
        b=local_result(dict(new=arm,alternate=dict(arm,lower=1.14),
                            aa=dict(arm,ratio1=1.001,ratio2=1)))
        self.assertEqual(b["local"],"other")
        c=local_result(dict(new=arm,alternate=dict(arm,delta1=1.95),
                            aa=dict(arm,ratio1=1,ratio2=.999)))
        self.assertEqual(c["local"],"slower")
        self.assertEqual(c["local2"],"other")
        d=local_result(dict(new=arm,alternate=arm,aa=dict(arm,ratio1=.89,ratio2=1)))
        self.assertEqual(d["local"],"unstable")

    def test_two_baselines(self):
        blocks=[dict(run=i,samples=dict(old=[100]*11,aa=[200]*11,
                                first=[102]*11,all=[105]*11)) for i in (1,2) for _ in range(6)]
        y=incremental(blocks,"first","all")
        self.assertEqual(y["extra_pp"],3)
        self.assertEqual(y["extra_lo"],1.5)
        self.assertEqual(y["extra_us"],3)
        self.assertEqual(incremental(blocks,"all","all")["extra_hi"],0)

    def test_sites(self):
        self.assertTrue(choose("attention_scope",dict(phase="update",layer=0)))
        self.assertFalse(choose("attention_scope",dict(phase="op",layer=0)))
        self.assertFalse(choose("lookup",dict(kind="time",phase="lookup",pattern="uniform")))
        self.assertFalse(choose("sites",dict(phase="op",index=1)))
        self.assertEqual(matched("air_model",[]),("new","new",1,1,0))
