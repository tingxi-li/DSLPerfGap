"""The panel guard and the analytic endpoints used by standalone readers."""
from unittest import TestCase
from .recheck import development, exact_rank, joint_rank


class TimingReaders(TestCase):
    def test_worst_member(self):
        speed,passed=development([.1,1.25])
        self.assertGreater(speed,1.1)
        self.assertFalse(passed)
        self.assertEqual(development([.1,1.2])[1],True)
        self.assertEqual(development([1.0])[1],False)
        self.assertEqual(development([1/1.1])[1],True)

    def test_guards(self):
        for values in ([],[0],[float("inf")],[-1]):
            with self.assertRaises(AssertionError):
                development(values)

    def test_ranks(self):
        self.assertEqual(exact_rank(31),11)
        for n in (8680,12008):
            self.assertEqual(joint_rank(31,n),4)
