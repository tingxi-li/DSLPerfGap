import unittest

from .fidelity import agreement,failure,screens


class Fidelity(unittest.TestCase):
    def test_attribution(self):
        self.assertEqual(failure(1,1,1),"ok")
        self.assertEqual(failure(0,1,1),"baseline")
        self.assertEqual(failure(1,0,1),"baseline")
        self.assertEqual(failure(1,1,0),"candidate")
        self.assertEqual(failure(0,1,0),"both")

    def test_absent_top(self):
        scores=dict(finite=True,exact=True,strict=True,max_abs=0.,rel_l2=0.)
        info=agreement("attention_scope","new",dict(pair=scores,reference=scores,passed=True,
                                                       phase="full",top1=False,parent_exact=None))
        self.assertIsNone(info["top_total"])
        self.assertEqual(info["ref_total"],1)
        self.assertEqual(info["ref_changed"],1)
        self.assertEqual(info["valid"],1)

    def test_tolerant(self):
        q=dict(study="lm_scope",pr=26234,primary=1,held="ok",all="ok",all_strict=0,
               all_exact=0,all_top_changed=1,all_ref_changed=3,all_old_to_ref=2,decision="faster")
        table={x["gate"]:x for x in screens([q])}
        self.assertEqual(table["held"]["faster"],1)
        self.assertEqual(table["all"]["faster"],1)
        self.assertEqual(table["strict"]["passed"],0)
        self.assertEqual(table["exact"]["passed"],0)
        self.assertEqual(table["argmax_old"]["passed"],0)
        self.assertEqual(table["argmax_reference"]["passed"],0)
        q.update(all_top_changed=None,all_ref_changed=0,all_old_to_ref=0,all_strict=1)
        table={x["gate"]:x for x in screens([q])}
        self.assertEqual(table["argmax_old"]["missing"],1)
        self.assertEqual(table["argmax_reference"]["passed"],1)
        self.assertEqual(table["strict"]["passed"],1)


if __name__=="__main__":
    unittest.main()
