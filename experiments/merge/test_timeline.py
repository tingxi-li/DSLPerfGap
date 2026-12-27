import unittest
from . import timeline_report as report
from . import timeline_source as src
from .design import read


class TestDiscussions(unittest.TestCase):
    def test_times(self):
        a,b,c="2025-01-01T02:30:00+02:00","2025-01-01T01:00:00Z","2025-01-02T01:00:00Z"
        self.assertEqual(src.period(a,a,b),"pre")
        self.assertEqual(src.period(a,"",b),"undated_edit")
        self.assertEqual(src.period(a,b,b),"changed")
        self.assertEqual(src.period(b,c,b),"after")
        self.assertEqual(src.period("","",c),"unknown")
        with self.assertRaises(AssertionError):
            src.period(b,a,c)

    def test_pattern(self):
        x=src.signature("Initial trial ran slower by 3.5%\r\n")
        y=src.signature("Initial trial ran slower by 3.5%\n")
        self.assertEqual(x["sha256"],y["sha256"])
        self.assertNotEqual(x["raw_sha"],y["raw_sha"])
        self.assertTrue(x["signal"] and x["numeric"])
        self.assertTrue(src.signature("吞吐有所下降")["signal"])
        self.assertFalse(src.signature("test for parity")["signal"])

    def test_inclusion(self):
        eligible=dict(period="pre",actor="other",timing=1,signal=0,numeric=0)
        self.assertTrue(report.target(eligible))
        for patch in (dict(period="undated_edit"),dict(actor="marked_bot"),
                      dict(actor="unknown"),dict(timing=0)):
            self.assertFalse(report.target(eligible|patch))

    def test_ledger(self):
        v=report.ledger()
        self.assertEqual(sum(q["comments"] for q in v.values()),2658)
        self.assertEqual(sum(q["dated"] for q in v.values()),1740)
        self.assertEqual(sum(q["undated"] for q in v.values()),840)
        self.assertEqual(sum(q["pair"] for q in v.values()),12)
        self.assertEqual(sum(q["numeric"] for q in v.values()),19)
        # Multiple comments from two different scopes, one PR.
        x=v["https://github.com/vllm-project/vllm/pull/60317"]
        self.assertEqual((x["pair"],x["n_pairs"],x["model_pair"],x["op_pair"]),(1,2,1,1))
        self.assertEqual((x["revised"],x["reported_slow"]),(1,1))

    def test_missing_and_duplicate(self):
        items=read(report.LABELS)
        idx=src.validate(read(src.PATH))
        with self.assertRaises(AssertionError):
            report.match(items[1:],idx)
        with self.assertRaises(AssertionError):
            report.match(items+[items[-1]],idx)
        with self.assertRaises(AssertionError):
            src.validate(read(src.PATH) + read(src.PATH)[:1])

    def test_drop_union(self):
        rows=[dict(caution=i,signal=j,reported_slow=i) for i in range(2) for j in range(2)]
        restrictions=dict(report.restrictions([dict.fromkeys((
            "numeric","new_numeric","body_numeric","pair","op_pair","model_pair","submitting_pair",
            "other_pair","body_residual","discussed","undated_observation","revised","clear"),0)|r for r in rows]))
        self.assertEqual(len(restrictions["drop_both"]),1)
        for k in ("reported_slow","signal","caution"):
            self.assertEqual(len(restrictions["drop_"+k]),2)
