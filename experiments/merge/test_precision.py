"""Directly perturb each paired duration and compare with the order margins."""
from fractions import Fraction
import random
import unittest

from .precision import margins, bounds, exact, STEP, SCALE


class TestPrecision(unittest.TestCase):
    def test_equalities(self):
        # Speed ties are accepted. Slowdown ties do not qualify.
        g=[(11,10)]*31
        h=[(5,6)]*31
        dev,_,loss=margins([g,h,h])
        self.assertEqual((dev,loss),(0,0))
        x=bounds(dict(gain_num=dev,loss_num=loss,primary=1,old_loss=0),0)
        self.assertEqual(x["dev"],1)
        self.assertEqual(x["both"],0)

    def test_lower_must_pass_twice(self):
        g=[(11,10)]*31
        h=[(5,7)]*21+[(5,5)]*10
        self.assertEqual(margins([g,h,h])[-1],5)
        self.assertLess(margins([g,h,[(5,5)]+h[1:]])[-1],0)

    def test_direct(self):
        rng=random.Random(4019)
        for _ in range(100):
            blocks=[[(rng.randint(20,80),rng.randint(20,80)) for _ in range(31)] for _ in range(3)]
            d,a,l=margins(blocks)
            for e in range(-15,16):
                g,u,v=blocks
                vals=sorted(Fraction(y+e,x-e) for x,y in g)
                self.assertEqual(vals[15]<=Fraction(10,11),d>=21*e)
                def latency(z,k):
                    return sorted(Fraction(y-e,x+e) for x,y in z)[k]
                self.assertEqual(latency(g,15)>Fraction(6,5),a>11*e)
                self.assertEqual(min(latency(u,10),latency(v,10))>Fraction(6,5),l>11*e)

    def test_preserve_primary_after_snap(self):
        g=[(11*STEP-1,10*STEP)]*31
        h=[(5*STEP,6*STEP+1)]*31
        t=exact(dict(admitted=0,alarm=0,harmed=1),[g,h,h])
        self.assertEqual((t["gain"],t["gain_step"],t["gain_step_diff"]),(0,1,1))
        self.assertEqual((t["loss"],t["loss_step"],t["loss_step_diff"]),(1,0,1))
        self.assertEqual(t["aligned"],186)
        self.assertEqual(t["loss_step_tie"],1)
        g[0]=(11*STEP-SCALE//4,10*STEP)
        t=exact(dict(admitted=0,alarm=0,harmed=1),[g,h,h])
        self.assertIsNone(t["gain_step"])
        self.assertEqual(t["aligned"],185)
