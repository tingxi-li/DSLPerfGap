"""Offline tests for the extra controls, admission v. localization and exposure."""
from itertools import combinations, product
from math import prod
import unittest

import numpy as np

from .decision import decision
from .exposure import crossing, expected_max, two_cases
from .functional_design import grid
from .functional_report import jobs
from .int4_design import grid as int4_grid, phases


class InterpretationTests(unittest.TestCase):
    def test_job_alignment(self):
        log = jobs()
        for pr, full, quick, scalar in [(12859, 168, 28, 24), (12858, 120, 20, 24), (952, 54, 4, 18)]:
            original = [r for r in grid(pr) if not r["quick"]]
            self.assertEqual((len(original), len(grid(pr))-len(original)), (full, quick))
            self.assertEqual(sum(r["dim"] is None for r in original), scalar)
            if pr in log:
                self.assertEqual(sum(r["entry"] == log[pr]["mark"] for r in original), scalar)
        # Both Boolean tests already contain the same shape and axis.
        for pr in (12859, 12858):
            self.assertTrue(any(x["shape"] == "4096x256" and x["dim"] == 0
                                and x["dtype"] == "float16" for x in grid(pr)))

    def test_int4_geometry(self):
        rows = int4_grid()
        self.assertEqual(sum("module" in phases(x) for x in rows), 21)
        self.assertEqual(len({r["index"] for r in rows}), len(rows))
        for x in rows:
            if "module" in phases(x):
                self.assertEqual(x["inner_width"] % 128, 0)
                self.assertEqual(x["h"] % 128, 0)
        self.assertEqual({x["m"] for x in rows if x["e"] == 256}, {1, 8, 64})

    def test_crossing(self):
        self.assertIsNone(crossing(1., 2.))
        self.assertIsNone(crossing(-1., -2.))
        self.assertIsNone(crossing(0., 2.))
        for d, h in [(-1., 1.), (-19., 2.), (-.25, 88.)]:
            p = crossing(d, h)
            self.assertAlmostEqual(d*(1-p)+h*p, 0)
        def details(d, old, lo, hi):
            return dict(delta=d, old=old, lo=lo, hi=hi, mean=d)
        row = two_cases(details(-2, 10, -3, -1), details(8, 60, 6, 10))
        self.assertEqual(row["p"], .2)
        self.assertAlmostEqual(row["time_share"], .6)
        self.assertEqual(row["lower"], 1/11)
        self.assertEqual(row["upper"], 1/3)
        uncertain = two_cases(details(-2, 10, -3, 1), details(8, 60, 6, 10))
        self.assertEqual((uncertain["lower"], uncertain["upper"]), (None, None))

    def test_expected_max(self):
        for items in [[], [(91, 0)], [(9, 1), (12, .6)],
                      [(3, .7), (2, .6), (3, .7), (.2, .8), (25, .02)]]:
            mean = 0.
            for mask in product([False, True], repeat=len(items)):
                prob = prod(p if m else 1-p for (_,p), m in zip(items, mask))
                mean += prob*max((x for (x,_), m in zip(items, mask) if m), default=0)
            self.assertAlmostEqual(expected_max(items), mean)

    def test_no_alarm_rejection(self):
        _, y = list(decision([.98, 1.5], [0, 1], [1, 1], np.array([[0]]), [1.1]))
        self.assertEqual((y["pass0"], y["blocked_silent"], y["same_input"]), (0,1,0))
        _, y = list(decision([.8, 1.2], [0, 1], [1, 1], np.array([[1]]), [1.1]))
        self.assertEqual((y["in_set"], y["same_input"]), (1, 0))
        alternatives = np.array(list(combinations(range(3),2)))
        yes, veto = list(decision([.1, 1.3, .7], [0, 1, 0], [1,2,3], alternatives, [1.1]))
        self.assertEqual(yes["pass0"], 2/3)
        self.assertEqual(veto["pass0"], 1/3)
        self.assertEqual(yes["same_input"], 2/3)
        self.assertEqual(yes["passed_untested"], 1/3)
        self.assertEqual(veto["seconds"], 4.)


if __name__ == "__main__":
    unittest.main()
