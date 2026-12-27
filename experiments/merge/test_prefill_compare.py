from unittest import TestCase

from .prefill_compare import rebase,summarize


class PairedBaseline(TestCase):
    def test_same_block_first(self):
        obs={"samples":{"old":[1,5,8],"u1":[2,1,7],"new":[3,7,9]},"order":[(),(),()]}
        alt=rebase(obs,"u1","new")
        self.assertEqual(alt["ratio"],1.5)
        self.assertNotEqual(alt["ratio"],alt["new_us"]/alt["old_us"])
        self.assertEqual(obs["samples"]["old"],[1,5,8])

    def test_confirmation_and_top1(self):
        values=[dict(model="q",chunk=2,base="u1",arm="new",run=i,request=j,doc=str(100*i+j),
                     ratio=(.9,1.05,1.04)[i],valid=True,arm_exact=False,baseline_exact=True,
                     agrees_with_stock=j!=0) for i in range(3) for j in range(6)]
        item,=summarize(values)
        self.assertEqual((item["worse"],item["better"],item["base_exact"],item["same_top1"]),(1,0,18,10))
        self.assertAlmostEqual(item["ratio"],1.045)
        values[0]["doc"]=values[6]["doc"]
        with self.assertRaises(AssertionError):
            list(summarize(values))
