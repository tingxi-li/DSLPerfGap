from unittest import TestCase

from .simultaneous import decisions, statistic, lower_rank


class TimingSensitivityTests(TestCase):
    def sample(self, high=31, first=15):
        order = [["old", "aa", "new"]]*first + [["new", "old", "aa"]]*(31-first)
        return dict(order=order, samples=dict(old=[10.]*31, aa=[10.]*31,
                                             new=[13.]*high + [12.]*(31-high)))

    def test_rank_and_strict_margin(self):
        rank = lower_rank(31, 2170*4)
        self.assertEqual(rank, 4)
        obs = [statistic(self.sample(n), rank) for n in (31, 28, 27)]
        self.assertEqual([t["joint_lo"] for t in obs], [1.3, 1.3, 1.2])
        self.assertEqual([t["floor"] for t in obs], [3, 3, 2])
        one = decisions(obs, [])
        self.assertEqual((one["primary"], one["joint"], one["joint2"]), (1, 0, 0))
        self.assertIsNone(one["control"])
        obs[2] = obs[1]
        two = decisions(obs, [statistic(self.sample(), rank, "aa")]*2)
        self.assertEqual((two["joint2"], two["simultaneous"], two["control"]), (1, 1, 0))

    def test_still_require_same_realization(self):
        first = statistic(self.sample(), 4)
        screened = dict(first, lo=1.19)
        z = decisions([screened, first, dict(first, floor=2)], [])
        self.assertEqual((z["primary"], z["joint"], z["joint2"], z["screened"]), (1, 1, 0, 0))
        z = decisions([first, dict(first, start=1.2), first], [])
        self.assertEqual((z["orders"], z["halves"], z["both"]), (1, 0, 0))

    def test_missing_order(self):
        x = statistic(self.sample(first=0), 4)
        self.assertIsNone(x["first"])
        self.assertEqual(x["second"], 1.3)
        z = decisions([x]*3, [])
        self.assertEqual((z["primary"], z["orders"], z["crossed"]), (1, 0, 0))

    def test_bad_record(self):
        z = self.sample()
        z["order"][4] = ["old", "new", "new"]
        with self.assertRaises(AssertionError):
            statistic(z, 4)
