"""Boundary tests for the post hoc RQ synthesis, including ambiguous controls."""
import unittest
from fractions import Fraction
from .rq_evidence import probabilities, rule, parallel, alarms


class Evidence(unittest.TestCase):
    def test_subset_probability(self):
        self.assertEqual(probabilities(16, 0, 16), 0)
        self.assertEqual(probabilities(16, 3, 0), 0)
        for k in range(17):
            self.assertEqual(probabilities(16, 1, k), Fraction(k, 16))
        self.assertEqual(probabilities(16, 4, 13), 1)
        self.assertLess(probabilities(16, 4, 12), 1)

    def test_closed_flip(self):
        self.assertEqual(rule(.2, .8, 1.21, 2), "flip")
        self.assertEqual(rule(1.21, 2, .2, .8), "flip")

    def test_ambiguity(self):
        self.assertEqual(rule(.3, .9, 1.2, 1.5), "open")
        self.assertEqual(rule(.4, 1 / 1.1, 1.21, 1.4), "open")
        self.assertEqual(rule(.8, 1.4, .8, 1.4), "open")

    def test_exclusion_with_one_uncertain_end(self):
        self.assertEqual(rule(.96, 1.23, 1.24, 1.45), "excluded")
        self.assertEqual(rule(.81, .9, 1.1, 1.2), "excluded")
        self.assertEqual(rule(.71, .82, .75, .84), "excluded")
        self.assertEqual(rule(1 / 1.1, .92, 1.25, 1.45), "excluded")

    def test_square_orientation(self):
        cells = {("5", str(i)): {"m": i % 2, "n": i // 2} for i in range(4)}
        edges = {}
        for a, b in ((1, 0), (2, 3), (0, 2), (1, 3)):
            edges["5", frozenset((str(a), str(b)))] = dict(
                method="joint", mode="graph", pr="5", a=str(a), b=str(b), coordinate="m",
                label_a="gain", label_b="loss" if a == 1 and b == 0 else "within",
                start=a, end=b, status="flip" if (a, b) == (1, 0) else "excluded")
        q, = parallel(edges, cells, [dict(pr="5", a="0", b="1", c="2", d="3")])
        self.assertEqual((q["a"], q["b"], q["c"], q["d"]), ("1", "0", "3", "2"))
        self.assertEqual((q["context"], q["label_c"], q["label_d"]), ("n", "within", "gain"))

    def test_guard_equality(self):
        row = dict(screen_mean_pass=1, screen_worst=1.20, frame="A", screen_guard=0, losses=0, resolvable=0)
        gates = {r["rule"]: r for r in alarms([row]) if r["panel"] == "all"}
        self.assertEqual(gates["item_1.20"]["blocked_other"], 0)
        self.assertEqual(gates["item_1.15"]["blocked_unresolved"], 1)
