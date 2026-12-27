"""Tests for attribution and the complete-setting sampling denominator."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from unittest import TestCase
from .consumer_coverage import FIELDS,MENU,SIZE,aggregate,draw,group
from .published_models import compare,summarize


class ConsumerCoverage(TestCase):
    def test_design(self):
        self.assertEqual(min(MENU.values()),4)
        self.assertEqual(len(MENU),17)
        self.assertEqual(sum(MENU.values()),624)
        self.assertEqual(Counter(group(p) for p in MENU),Counter(original=8,rms=1,additional=8))
        for label in ("original","additional","rms"):
            items=[v for p,v in MENU.items() if group(p)==label]
            self.assertEqual(SIZE[label],(len(items),sum(items)))

    def test_probabilities(self):
        statuses=("loss","loss","gain","gain","unstable","invalid","unresolved","bounded")
        counts=Counter(statuses)
        for n in range(1,len(statuses)+1):
            cases=list(combinations(statuses,n))
            tally=Counter()
            for sample in cases:
                s=set(sample)
                tally["any_loss"]+="loss" in s
                tally["any_gain"]+="gain" in s
                tally["both"]+={"gain","loss"}<=s
                tally["rejected_draw"]+=bool({"invalid","unstable"}&s)
                tally["only_rejected"]+=s<={"invalid","unstable"}
            self.assertEqual(draw(counts,n),{k:F(tally[k],len(cases)) for k in FIELDS})
        expected=aggregate("all",[counts,Counter(invalid=4)],4)
        self.assertEqual(expected["only_rejected"],1)
        self.assertEqual(expected["any_gain"],draw(counts,4)["any_gain"])

    def test_checks_precede_ratio(self):
        obs=[]
        for i,key in enumerate(["slower","faster","inside","unresolved","unstable","invalid"]):
            row=compare(77098,"test",dict(model="m"),key,"x" if i>3 else "1.55",str(i))
            if i>3:
                self.assertFalse(row["eligible"] or row["ratio"] or row["pct"])
            obs.append(row)
        table=summarize(obs)
        self.assertEqual((table["both"],table["settings"],table["eligible"],table["models"]),(1,6,4,1))
        with self.assertRaises(AssertionError):
            summarize(obs+[obs[0]])
        with self.assertRaises(AssertionError):
            draw(Counter(loss=2),4)
