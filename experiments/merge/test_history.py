"""Regression tests for negative-control attribution and unobserved values."""
import unittest
import json

from .control_history import ATTEMPTS, compare_left_right, files, identity, interrupted, probe


class TestHistory(unittest.TestCase):

    def test_launch_fields(self):
        def arm(label,threads):
            return dict(phase="full",arm=label,launch=json.dumps({f"paged/2/4/1/{threads}/1024":24,
                                                        "write/2/4/1/128/0":24}))
        plans=[arm("old",128),arm("aa",128),arm("new",256),arm("restore",256)]
        self.assertEqual(compare_left_right(plans),(128,256))
        with self.assertRaises(AssertionError):
            compare_left_right(plans[:-1]+[arm("restore",128)])

    @unittest.skipUnless((ATTEMPTS/"backend").is_dir(),"new replication")
    def test_interruption(self):
        index=list(files(ATTEMPTS))
        self.assertEqual(sum(t["used_for_timing"] for t in index),0)
        self.assertEqual(sum(1-v["complete"] for v in index),1)
        end,arms=interrupted(ATTEMPTS/"backend")
        self.assertNotIn("output",end)
        self.assertEqual((end["request"],arms),(4,(128,256)))
        recheck=list(probe(ATTEMPTS/"backend"))
        self.assertEqual(sum(v["repeats"] for v in recheck),20)
        self.assertEqual(sum(v["traces"] for v in recheck),40)

    @unittest.skipUnless((ATTEMPTS/"backend").is_dir(),"new replication")
    def test_crossed_diagnosis(self):
        rows=list(identity(ATTEMPTS))
        self.assertEqual(len(rows),18)
        self.assertTrue(all(v["new_reproduced_by_old"] and v["old_reproduced"] for v in rows))
        q,=[t for t in rows if not t["old_equals_new"]]
        self.assertEqual(q["failed_arms"],"new restore")
        self.assertEqual((q["pass_id"],q["n"],q["first_output"],q["first_input"]),("smoke2",64,19,20))
        self.assertLess(q["relative"],.005)
