"""No GPU, CUDA SDK or project checkouts required."""
from fractions import Fraction as F
from math import comb
from unittest import TestCase

from .mapping_design import PRS, arms, config, design, edges, timing_order, verify
from .mapping_report import (GAIN, LOSS, comparisons, decide, joint, label, samples, stable,
                             summarize, to_ticks)


class MappingTest(TestCase):
    def test_grid(self):
        verify()
        self.assertEqual([len(design(p)) for p in PRS], [23, 23, 13, 13])
        for pr in PRS:
            x = design(pr)
            for e in edges(pr):
                a, b = x[e["a"]], x[e["b"]]
                key = {"fixed_m": "m", "fixed_W": "work", "fixed_L": "length"}[e["axis"]]
                self.assertEqual(a[key], b[key])
                self.assertNotEqual(a["index"], b["index"])
            for t in x:
                for arm in arms(pr)[3:]:
                    z = config(t, arm)
                    self.assertEqual(z["loop"] * z["participants"], z["elements"])

    def test_control(self):
        self.assertEqual(config(design(43354)[0], "w32")["participants"], 512 * 8)
        self.assertEqual(config(design(6835)[0], "w1")["participants"], 512 * 256)
        t = design(6998)[0]
        self.assertEqual(config(t, "idle")["grid"], config(t, "y32")["grid"])
        self.assertEqual(config(t, "idle")["active"], config(t, "y2")["active"])

    def test_order(self):
        for pr in PRS:
            blocks = timing_order(pr, 1, "evict")
            self.assertEqual(len(blocks), 31)
            self.assertNotEqual(blocks, timing_order(pr, 2, "evict"))
            names = [f'{q["index"]}:{k}' for q in design(pr) for k in arms(pr)]
            for seq in blocks:
                self.assertCountEqual(names, seq)

    def test_paired(self):
        # The interaction is constructed before taking the median.
        a = {"old": [10**6] * 31, "new": [2 * 10**6] * 31}
        b = {"old": [4 * 10**6] * 31, "new": [12 * 10**6] * 31}
        r, d = samples(a, b, "new", "old")
        self.assertEqual(r, [F(3, 2)] * 31)
        self.assertEqual(d, [F(7)] * 31)
        self.assertEqual(samples(b, a, "new", "old")[0][0], F(2, 3))
        self.assertTrue(stable(dict(a, aa=[11 * 10**5] * 31)))
        self.assertFalse(stable(dict(a, aa=[4 * 10**6] * 31)))
        self.assertEqual(to_ticks([1.234567] * 31)[0], 1234567)

    def test_references_and_screen(self):
        a = {"old": [10**6] * 31, "new": [2 * 10**6] * 31, "aa": [2 * 10**6] * 31}
        refs = [samples(a, None, "new", k) for k in ("old", "aa")]
        v = summarize([[refs[1]], refs, refs], True, "ordinary")
        self.assertEqual((v["lo"], v["ratio"], v["hi"]), (1, F(3, 2), 2))
        self.assertEqual(decide(v, "above", LOSS), "open")
        self.assertEqual(decide(v, "below", GAIN), "refute")
        self.assertEqual(joint(["support", "open"]), "unresolved")
        self.assertEqual(joint(["open", "refute"]), "refute")
        self.assertEqual(joint(["no_movement", "refute"]), "unresolved")
        self.assertEqual(label(GAIN, GAIN, True), "open")
        self.assertEqual(label(LOSS, LOSS, True), "open")

    def test_tail_budget(self):
        tails = sum(16 * sum(map(len, comparisons(p).values())) *
                    (len(design(p)) + len(edges(p))) for p in PRS)
        self.assertEqual(tails, 16640)
        self.assertLess(tails, 200000)
        self.assertLess(200000 * sum(comb(31, x) for x in range(3)) / 2**31, 0.05)
