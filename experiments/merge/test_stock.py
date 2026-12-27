import unittest

from .stock_report import acceptable, paired


class RebaseTests(unittest.TestCase):
    def test_matched_denominator(self):
        q={"inner":1,"order":list(range(11)),
           "samples":{"stock":[10.]*5+[1.]*5+[20.],"old":[1.]*5+[10.]*5+[10.]}}
        r=paired(q,"stock","old")
        self.assertAlmostEqual(r["ratio"],10/20)
        self.assertNotEqual(r["ratio"],r["new_us"]/r["old_us"])
        self.assertAlmostEqual(paired(q,"old","stock")["ratio"],2.0)
        self.assertEqual(r["delta"],-9.)
        self.assertEqual(q["samples"]["old"][0],1.)
        with self.assertRaises(AssertionError):
            paired(q,"stock","stock")

    def test_pair_equivalence(self):
        q=dict(valid=True,stock_strict=True,predictions=4,stock_top1=4,exact=False)
        self.assertTrue(acceptable(q))
        self.assertFalse(acceptable(q,True))
        self.assertFalse(acceptable(dict(q,stock_top1=3)))
        self.assertTrue(acceptable(dict(q,stock_top1=None,predictions=0)))
        self.assertFalse(acceptable(dict(q,stock_strict=False)))
