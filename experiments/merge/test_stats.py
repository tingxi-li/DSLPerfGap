"""CPU-only checks on order statistics, analysis endpoints, ranking and cost."""
from itertools import permutations
import unittest

import numpy as np

from .analyze import endpoints, schema
from .fg_design import FAMILY, generate
from .stats import interval, lower_rank, median_indices
from .policies import first_alarms, uniform_count, METRICS


class CostTests(unittest.TestCase):
    def test_expected_cost_with_first_stop(self):
        rng = np.random.default_rng(992)
        for n in range(1, 7):
            order = np.array(list(permutations(range(n))))
            for m in range(n+1):
                alarm = [True]*m + [False]*(n-m)
                label = rng.integers(2, size=n)
                cost = rng.random(n)
                for k in (1, 2, 3, 5):
                    exact = uniform_count(alarm, label, cost, k)
                    brute = first_alarms(order, alarm, label, cost, "queries", k)
                    for name in METRICS:
                        self.assertAlmostEqual(exact[name], brute[name], places=10)

    def test_late(self):
        order = np.array([[0, 1, 2]])
        def trial(k):
            return first_alarms(order, [0, 1, 1], [0, 0, 1], [.5, .25, .125], "seconds", k)
        for k, n, done, s, hit, late in [(.4, 1, 0, .5, 0, 0), (.5, 1, 1, .5, 0, 0),
                                          (.6, 2, 1, .75, 0, 1), (.75, 2, 2, .75, 1, 0),
                                          (2, 2, 2, .75, 1, 0)]:
            r = trial(k)
            self.assertEqual((r["cases"], r["completed"], r["seconds"], r["hit"], r["late"]),
                             (n, done, s, hit, late))
            self.assertEqual(r["located"], 0)
            self.assertEqual(r["miss"], 1-hit)

    def test_invalid_and_coincident_labels(self):
        groups, grid = schema("cohort")
        i = 8
        dev, *held = grid[i]
        def measure(x):
            return dict(ratio=x, lo=x, hi=x, exact=1, valid=1, pr_lo=x, family_lo=x, delta=1,
                        delta_lo=1, seconds=.1)
        x = {(i, j, r): measure(.8 if j == dev else 1.) for j in grid[i] for r in range(3)}
        def pr():
            return next(p for p in endpoints("cohort", x)[0] if p["id"] == i)
        x[i, held[0], 1] = x[i, held[1], 2] = measure(1.3)
        self.assertEqual(pr()["harm"], 0)
        x[i, held[0], 2] = measure(1.2)
        self.assertEqual(pr()["harm"], 0)
        x[i, held[0], 2] = measure(1.21)
        self.assertEqual((pr()["harm"], pr()["harm2"], pr()["primary"]), (1, 0, 1))
        del x[i, held[1], 2]
        self.assertEqual((pr()["complete"], pr()["primary"]), (0, 0))

    def test_ranks(self):
        self.assertEqual(lower_rank(31), 11)
        self.assertEqual(lower_rank(31, 582), 5)
        self.assertEqual(interval(np.arange(31)), (15, 10, 20))
        for which in ("cohort", "history"):
            _, grid = schema(which)
            for seq in grid.values():
                for p in ("path", "boundary", "extremes", "minimum", "maximum"):
                    self.assertEqual(next(iter(seq.values()))[p] in ("0", 0), True)
                    self.assertEqual(sorted(int(c[p]) for c in seq.values()), list(range(len(seq))))


if __name__ == "__main__":
    unittest.main()
