"""Verify frozen held-out documents, local-only forecasts and margins."""
from collections import Counter
from unittest import TestCase

from . import greedy_plan as g
from . import light_design as d
from .stats import lower_rank
from .warper_design import verify


class Greedy(TestCase):
    def test_source(self):
        verify()
        self.assertIn(g.PR,d.MAIN)
        source=[t for t in d.printed() if t["pr"]==g.PR]
        self.assertEqual([x["rows"] for x in source],[16,64,256])
        self.assertNotIn(129280,set(g.VOCAB.values()))

    def test_prompts(self):
        unique=set()
        for r in range(4):
            for b in g.BATCH:
                groups=[tuple(q["document"] for q in g.documents(k,r,b)) for k in g.KEYS]
                self.assertEqual(len(set(groups)),1)
                self.assertEqual(len(set(groups[0])),b)
                self.assertEqual(tuple(t["document"] for t in g.documents("tiny",r,16)[:b]),groups[0])
            self.assertTrue(unique.isdisjoint(groups[0]))
            unique.update(groups[0])
        self.assertEqual(len(unique),64)
        self.assertEqual(len({g.documents("qwen",r,1)[0]["task"] for r in range(3)}),3)

    def test_order(self):
        self.assertEqual(len({g.seed(k,r) for k in g.KEYS for r in range(4)}),20)
        for key in g.KEYS:
            seen=set()
            for r in range(4):
                plan=g.plan(key,r)
                self.assertEqual(Counter(q["batch"] for q in plan),{1:2,4:2,16:2})
                self.assertTrue(all(q["vocab"]==g.VOCAB[key] and q["model"]==key for q in plan))
                seen.add(tuple((t["batch"],t["context"]) for t in plan))
            self.assertGreater(len(seen),1)

    def test_margins(self):
        self.assertEqual(g.status(.99,1.01,True),"unresolved")
        self.assertEqual(g.status(.99,1.01,True,2),"bounded")
        self.assertEqual(g.status(.97,.989,True),"gain")
        self.assertEqual(g.status(1.011,1.031,True),"loss")
        self.assertEqual(g.status(.80,.90,True,None),"gain")
        self.assertEqual(g.status(1.2,1.4,True,None),"unresolved")
        self.assertEqual(g.status(1.21,1.4,True,None),"loss")
        self.assertEqual(g.status(1.21,1.4,False,None),"unstable")
        self.assertEqual(lower_rank(31,30*7*2**4),4)

    def test_forecast_excludes_new_full_measurement(self):
        old=dict(old_before=2000)
        cold=dict(old_before=40,old_ratio=.5,old_delta=-21)
        tail=dict(old_delta=-12)
        actual=g.forecast(old,cold,tail,4)
        self.assertEqual(actual,dict(unchanged=0.,relative=-50.,published=-1.5,cold=-1.05,tail=-.6))
        self.assertEqual(g.forecast(dict(**old,old_after=1,old_ratio=.001,aa_delta=-999),cold,tail,4),actual)
