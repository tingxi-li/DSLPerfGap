"""Cross-check support sizes, distances and evidence for a rounding edge."""
from unittest import TestCase

import numpy as np
from .support_prefix import plan,threshold
from .support_report import check,summary,LABELS,distance


def fixture():
    decimal,cases=plan(np.asarray([.8,.1,.1],np.float32))
    item=dict(**cases[0],decimal=decimal,rank=0,previous_fp=0,
              cross_fp=threshold(0),cutoff_fp=threshold(0),step=0,
              oracle_old=0,oracle_new=0,old_new=0)
    for k in LABELS:
        item.update({k+a:b for a,b in [("_size",1),("_mass",0.),("_xor",0),("_rev_size",1),
                                        ("_top",True),("_rev_xor",0),("_order",0)]})
    return item


class TestReport(TestCase):
    def test_equal(self):
        value=check(fixture())
        self.assertEqual(value["top"],1)
        self.assertEqual(value["through_ulp"],0)
        totals,=list(summary([value]))
        self.assertEqual((totals["close"],totals["equal"],totals["rows"]),(1,1,1))

    def test_counts(self):
        t=dict(fixture(),new_size=2,new_xor=1,new_order=1,old_new=1,oracle_new=1)
        self.assertEqual(check(t)["all_equal"],0)
        with self.assertRaises(AssertionError):
            check(dict(t,new_xor=2))
        with self.assertRaises(AssertionError):
            check(dict(t,rank=1))
        with self.assertRaises(AssertionError):
            distance(10,5,3)
