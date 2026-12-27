"""Cross-check the first-alarm calculation by enumerating ordered mixed subsets."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from unittest import TestCase

from .balanced import draw, mix, counts, pmf


def frequencies(seq):
    return counts([{"loss":x,"alarm":y} for x,y in seq],"loss")


def empirical(x,y,k,m):
    total=Counter()
    n=0
    for a in combinations(x,k):
        for b in combinations(y,m):
            for trial in permutations(a+b):
                n+=1
                total["coverage"]+=any(x for x,y in trial)
                for loss,warn in trial:
                    total["tests"]+=1
                    if warn:
                        total["alarm"]+=1
                        total["located"]+=loss
                        total["unconfirmed"]+=1-loss
                        break
    return {k:Fraction(total[k],n) for k in ("coverage","located","alarm","unconfirmed","tests")}


class Balance(TestCase):
    def test_all_orders(self):
        x=[(0,1),(1,1),(0,0),(1,0)]
        y=[(1,1),(1,1),(0,0)]
        for k,m in ((1,0),(0,2),(2,1),(2,2),(3,1),(3,3),(4,3)):
            self.assertEqual(mix(frequencies(x),frequencies(y),k,m),empirical(x,y,k,m))

    def test_first_unconfirmed(self):
        full=mix((5,0,5,0),(5,5,5,5),2,2)
        self.assertEqual(full,dict(tests=1,alarm=1,coverage=1,located=Fraction(1,2),unconfirmed=Fraction(1,2)))

    def test_no_screen_alert(self):
        self.assertEqual(mix((4,2,0,0),(4,4,0,0),1,1),dict(tests=2,alarm=0,coverage=1,located=0,unconfirmed=0))

    def test_impossible(self):
        self.assertRaises(AssertionError,draw,(2,2,1,0),1)
        self.assertRaises(AssertionError,draw,(2,1,1,0),3)
        self.assertRaises(AssertionError,draw,(2,0,1,1),2)

    def test_randomization(self):
        self.assertEqual(pmf([Fraction(1,3),Fraction(1,2),1,0]),
                         [0,Fraction(1,3),Fraction(1,2),Fraction(1,6),0])
