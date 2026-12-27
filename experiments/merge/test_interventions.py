"""Coverage and loss/benefit accounting independent of the measured timings."""
import unittest
from collections import Counter

from .interventions import GAIN, LOSS, assign, bounds, classify, origin, paired, stable


def band(lo, hi=None, dlo=0, dhi=0):
    return dict(lo=lo, hi=lo if hi is None else hi, dlo=dlo, dhi=dhi)


class Controls(unittest.TestCase):
    def test_same_block_not_marginal_medians(self):
        x, y = paired([1,10,4], [10,10,1])
        self.assertEqual(x, [.25, 1, 10])
        self.assertEqual(y, [-3, 0, 9])

    def test_both_denominators_and_runs(self):
        observations = [paired([1]*31, [r]*31) for r in (1.7, 1.5, 1.1, 1.4)]
        actual = bounds(observations, 3)
        self.assertEqual(actual["lo"], 1.1)
        self.assertEqual(actual["hi"], 1.7)
        self.assertEqual(actual["ratio"], 1.6)
        self.assertEqual(classify(actual, band(1), band(.5))["loss"], 0)

    def test_envelopes(self):
        x = list(range(1,32))
        self.assertEqual(bounds([(x,x)], 3)["hi"], 29)
        self.assertEqual(bounds([(x,x)], 11)["lo"], 11)

    def test_not_just_threshold_movement(self):
        z = classify(band(1.25), band(1.20), band(.96))
        self.assertEqual((z["cleared"], z["recovered"]), (1,0))
        z = classify(band(1.5), band(1.19, 1.21), band(.8))
        self.assertEqual((z["cleared"], z["recovered"]), (0,0))

    def test_require_same_workload_and_absolute_bound(self):
        z = classify(band(1.35), band(1.1), band(.82, dhi=-2))
        self.assertEqual((z["recovered"], z["saved2"]), (1,0))
        z = classify(band(1.35), band(1.1), band(.82, dhi=-2.1))
        self.assertEqual((z["recovered"], z["saved2"]), (1,1))

    def test_benefit_can_be_forfeited_without_regression(self):
        z = classify(band(.8), band(1.0), band(1.25))
        self.assertEqual((z["forfeited"], z["created"], z["retained"]), (1,0,0))

    def test_ambiguous_does_not_prove_forfeiture(self):
        z = classify(band(.8), band(.90,1.1), band(1.125))
        self.assertEqual((z["forfeited"], z["retained"]), (0,0))

    def test_new_loss_requires_previously_safe_merge(self):
        for left, n in ((band(.82),1), (band(LOSS),1), (band(1.19, 1.21),0)):
            z = classify(left, band(1.4), band(1.15, dlo=3))
            self.assertEqual((z["created"], z["created2"]), (n,n))

    def test_strict_limits(self):
        self.assertEqual(classify(band(GAIN), band(1), band(1.15))["gain"], 0)
        self.assertEqual(classify(band(LOSS), band(1), band(.6))["loss"], 0)
        self.assertEqual(classify(band(1.3), band(1), band(GAIN))["recovered"], 0)

    def test_negative_control_overrides_arm(self):
        self.assertTrue(stable(dict(old=[2]*31, aa=[3]*31)))
        self.assertFalse(stable(dict(old=[2]*31, aa=[4]*31)))
        z = classify(band(1.7), band(.8), band(.5), valid=False)
        self.assertEqual((z["merged"], z["recovered"], z["cleared"]), ("unstable",0,0))

    def test_no_vacuous_success(self):
        case = dict(source="loss", **classify(band(1.5), band(1), band(.7)))
        x = assign([case], Counter(loss=2))
        self.assertEqual(x["all_recovered"], 0)
        self.assertEqual(x["all_matched_recovered"], 1)
        self.assertEqual(x["all_retained"], 0)
        self.assertEqual(x["all_matched_retained"], 0)

    def test_first_screen_is_not_confirmation(self):
        t = dict(dev="0", in_denominator="1", confirmed="0", hi0=".8", hi1=".89", hi2=".92")
        self.assertEqual(origin(t), "other")
        t["hi2"] = ".82"
        self.assertEqual(origin(t), "gain")
        t["dev"] = "1"
        self.assertEqual(origin(t), "development")
        self.assertEqual(origin(None), "extra")
