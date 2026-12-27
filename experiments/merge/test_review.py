"""Public body evidence is separate from the A100 timing decision."""
from collections import Counter
import math
import unittest

from .review_report import count,evidence,reported
from .review_sources import verify_claims,verify_pairs


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.claims,cls.pairs=evidence()
        cls.devices,cls.by_pr=reported(cls.pairs)

    def test_denominators(self):
        self.assertEqual(Counter(v["operator"] for v in self.claims),{"pair":18,"gain":7,"-":27})
        self.assertEqual(sum(int(v["api_merged"]) for v in self.claims),37)
        self.assertEqual(len(self.by_pr),16)
        self.assertEqual(len(self.devices),17)
        self.assertEqual(sum(v["exact"] for v in self.by_pr.values()),14)
        self.assertFalse(self.by_pr[18930]["reported_pass"])
        self.assertEqual(self.by_pr[33137]["reports"],2)
        self.assertEqual(sum(r["entries"] for r in self.devices),147)
        self.assertEqual(len({(q["pr"],q["index"]) for q in self.pairs}),137)

    def test_approximate_not_a_decision(self):
        for p in (9648,67977):
            x=self.by_pr[p]
            self.assertFalse(x["exact"])
            self.assertNotIn("reported_pass",x)
            self.assertNotIn("reported_min",x)

    def test_wrong_revision_and_sign(self):
        with self.assertRaises(AssertionError):
            verify_claims([dict(self.claims[0],old="0"*40),*self.claims[1:]])
        with self.assertRaises(AssertionError):
            verify_pairs([dict(self.pairs[0],speedup=1/float(self.pairs[0]["speedup"])),
                          *self.pairs[1:]],self.claims)
        # Time decreases, throughput increases.
        out={(int(v["pr"]),int(v["ordinal"])):float(v["speedup"]) for v in self.pairs}
        self.assertAlmostEqual(out[4233,0],110.531/95.808)
        self.assertAlmostEqual(out[122970,0],602.629893/595.781814)
        self.assertAlmostEqual(out[11053,0],52746699/530795)

    def test_collapse_and_all_devices(self):
        def entry(device,index,speed):
            return dict(pr=1,frame="I",device=device,index=index,metric="latency",basis="reported",speedup=speed)
        parts=[entry("a",1,1),entry("a",1,4),entry("a",2,1),entry("b",1,1)]
        _,d=reported(parts)
        row=d[1]
        self.assertAlmostEqual(row["reported_max"],math.sqrt(2))
        self.assertFalse(row["reported_pass"])
        self.assertTrue(row["reported_all"])
        self.assertEqual(row["reported_min"],1)

    def test_require_eligible_admission(self):
        v=dict(eligible=1,admitted=1,repeated=0,confirmed=1,held_harmed=3,confirm_plus2=0,pr=101)
        group=[v,dict(eligible=0,admitted=0),dict(eligible=1,admitted=0,held_harmed=12)]
        result=count("panel","test",group)
        self.assertEqual(result["confirmed_prs"],"101")
        self.assertEqual(result["inputs"],3)
        self.assertEqual(result["confirm_repeat"],0)
        self.assertEqual(result["eligible"],2)


if __name__=="__main__":
    unittest.main()
