"""The all-old control is a separate denominator within each randomized block."""
import unittest

from .model_sensitivity import details, envelope, label, reversals, swap


def synthetic(old=1.0, duplicate=1.0, failed=()):
    rows = []
    for r in range(3):
        for j in range(6):
            for arm, value in (("aa", duplicate), ("all", .95), ("quarter", 1.04), ("first", 1.001)):
                rows.append(dict(study="sites", op="gn", pr=1112, model="example", size=224,
                                 batch=1, run=r, request=j, arm=arm, phase="full", ratio=value/old,
                                 delta=value-old, alt=value/duplicate, old_us=old, new_us=value,
                                 setup_s=.1, wall_s=1, valid=int((arm, r, j) not in failed), exact=1))
    return list(details("sites", rows, []))


class Baselines(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(label(.99, 1.01), "inside")
        self.assertEqual(label(1.01, 1.015), "unresolved")
        self.assertEqual(label(.92, .99), "unresolved")
        self.assertEqual(label(1.01001, 1.015), "slower")
        self.assertEqual(label(.92, .989), "faster")

    def test_swap_paired(self):
        r = dict(order=[["new","aa","old"]]*11, inner=1,
                 samples=dict(old=[1]*11, aa=[1, 2, 3]*3+[2]*2,
                              new=[1, 8, 6]*3+[8]*2))
        self.assertEqual(swap(r, "new")["ratio"], 2.)
        self.assertEqual(r["samples"]["old"][0], 1.)

    def test_clean_first_site(self):
        rows = synthetic()
        self.assertEqual(len(rows), 3)
        rev = {x["scope"]:x for x in reversals(rows)}
        self.assertEqual(rev["first"]["every"], "inside")
        self.assertEqual(rev["first"]["flip_both_material"], 0)
        self.assertEqual(rev["quarter"]["flip_both_material"], 1)
        self.assertEqual(rev["quarter"]["flip_without_one"], 1)

    def test_rejection_and_stability(self):
        self.assertEqual(set(x["every"] for x in synthetic(duplicate=1.02)), {"unstable"})
        rows = {x["arm"]:x for x in synthetic(failed=(("all", 0, 2), ("first", 1, 3)))}
        self.assertEqual(rows["all"]["both_material"], "faster")
        self.assertEqual(rows["all"]["valid_all"], 0)
        self.assertEqual(rows["first"]["main_material"], "invalid")

    def test_envelope(self):
        d = envelope([[1]*6, [1.03]*6, [.98]*6, [1.004]*6])
        self.assertEqual((d["lower"], d["upper"]), (.98, 1.03))
        rows = {x["arm"]:x for x in synthetic(duplicate=.9901)}
        self.assertEqual(rows["first"]["main_material"], "inside")
        self.assertEqual(rows["first"]["alt_material"], "slower")
        self.assertEqual(rows["first"]["both_material"], "unresolved")


if __name__ == "__main__":
    unittest.main()
