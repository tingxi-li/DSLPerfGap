import unittest

from .long_transfer import decision,evaluate,predict


class LongAccountingTest(unittest.TestCase):
    def test_over_one(self):
        x=predict(dict(old_us="10",delta="2",ratio="1.19"),dict(old_us="80"),10)
        self.assertEqual((x["share"],x["naive"],x["scaled"]),(1.25,1.19,1.25))
        self.assertAlmostEqual(evaluate(x,True,1.27,1.23,1.28)["scaled_error_pp"],2.)

    def test_label_and_stability(self):
        x=dict(scaled=.99,naive=1.03)
        t=evaluate(x,True,1.02,.99,1.04)
        self.assertEqual((t["material"],t["scaled_decision"],t["naive_decision"]),(0,0,1))
        self.assertNotIn("scaled_error_pp",evaluate(x,False,1.02,.99,1.04))
        self.assertEqual([decision(s) for s in (.989,.99,1.01,1.011)],[-1,0,0,1])

    def test_missing(self):
        with self.assertRaises(AssertionError):
            predict(dict(old_us="10",ratio="1",delta="0"),dict(old_us="0"),24)
