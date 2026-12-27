from fractions import Fraction
from unittest import TestCase

from .factor_controls import (ENDPOINTS, compare, contributions, family,
                              measure, ratios, tail)


class FactorControls(TestCase):
    def test_family(self):
        self.assertEqual(ENDPOINTS,(2112,160))
        self.assertEqual(tail(31,5),Fraction(36457,2**31))
        self.assertEqual(tail(18,2),Fraction(19,2**18))
        self.assertLess(family(),Fraction(1,20))
        self.assertEqual(measure(list(range(31,0,-1)),31,5),(16,5,27))
        self.assertEqual(measure(list(range(1,19)),18,2),(9.5,2,17))

    def test_interaction_is_within_block(self):
        # Median(first)/median(second) would be 2.
        z={"a":[1,1,1],"b":[2,1,4],"c":[1,1,1],"d":[2,1,1]}
        self.assertEqual(ratios(z,(("a","b"),("c","d")))[2],[1,1,4])

    def test_magnitudes_after_pairing(self):
        t={a:[100]*3 for a in ("old","early","best","small")}
        t.update(late=[97,101,101],wide=[91,95,103],worst=[105,110,120],both=[91,95,103])
        self.assertEqual(contributions(t,"old"),dict(position=1,width=-5,screen=10,residual=0,magnitude=4))

    def test_strict_boundaries(self):
        for v in (1/1.2,1/1.1,1.1,1.2):
            self.assertEqual(compare(v,v),"open")
        self.assertEqual(compare(-1,0,False),"open")
        self.assertEqual(compare(-.2,.3,False),"inside")
        self.assertEqual(compare(1.5,1.7,False),"higher")
        self.assertEqual(compare(.5,.7),"lower")
