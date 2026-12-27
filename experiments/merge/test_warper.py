"""Invariants of local-to-model evaluation and tied-value comparisons."""
from collections import Counter
from unittest import TestCase

from .warper_check import flags
from .warper_design import KEYS,KS,STAGES,REPS,changes,documents,names,order,spec,verify
from .warper_nodes import difference
from .warper_report import decisions,events,matched,order_bounds,state,summarize,totals


def example(aa=1.,one_run=None):
    c=spec("tiny","decode",8)
    trials=[]
    for r in range(3):
        timings=[]
        for s in STAGES:
            for j in range(REPS):
                values={a:[1000.]*15 for a in names(c["k"])}
                value=1.5 if s!="model" else 1.03
                if r==one_run:
                    value=1.
                values["40941_new"]=[1000*value]*15
                values["40941_aa"]=[1000*aa]*15
                timings.append(dict(phase=s,doc=j,wall_s=1.,samples=values))
        trials.extend(events(dict(**c,run=r),timings))
    return list(matched(decisions(summarize(trials))))


class WarperTests(TestCase):
    def test_frame(self):
        verify()
        plan=[c for k in KEYS for c in order(k,1)]
        self.assertEqual(len(plan),120)
        self.assertEqual(sum(len(changes(c["k"])) for c in plan),348)
        self.assertNotIn(78409,changes(1))
        self.assertEqual(Counter(t["context"] for t in plan),dict(prefill=50,decode=50,two=20))
        for key in KEYS:
            for r in range(4):
                p=documents(spec(key,"prefill",1),r)
                self.assertEqual(len(p),9)
                self.assertEqual(Counter(q[0]["task"] for q in p),dict(qasper=3,multi_news=3,gov_report=3))
        self.assertEqual(order_bounds([7,5,3,1,8,9,2,6,4]),(2,8,1,9))

    def test_decisions_match_scope(self):
        out=example()
        self.assertEqual(len(out),5)
        t=next(x for x in out if x["pr"]==40941 and x["arm"]=="new")
        self.assertEqual(t["op_label"],"loss")
        self.assertEqual(t["model_label"],"loss")
        self.assertEqual(t["margin5"],"bounded")
        self.assertAlmostEqual(t["filter_residual"],-47)
        self.assertEqual(len([x for x in totals(out) if x["subset"]=="all"]),5)
        z=next(x for x in example(aa=1.015) if x["pr"]==40941 and x["arm"]=="new")
        self.assertEqual(z["model_label"],"unstable")
        self.assertEqual(z["op_label"],"loss")
        z=next(x for x in example(one_run=2) if x["pr"]==40941 and x["arm"]=="new")
        self.assertEqual(z["op_label"],"unresolved")
        self.assertEqual(z["model_label"],"unresolved")
        self.assertEqual(state(.99,1.,True,1),"unresolved")
        self.assertEqual(state(1.2,1.3,True),"unresolved")

    def test_tied_indices(self):
        z=dict(raw=True,ranked=True,valid_ids=True,unique=True,gather=True,filtered=True,
               valid=True,same_order=False,same_set=False)
        self.assertTrue(flags(z))
        self.assertFalse(flags(dict(z,valid=False,unique=False)))
        with self.assertRaises(AssertionError):
            flags(dict(z,same_order=True))
        with self.assertRaises(AssertionError):
            flags(dict(z,gather=False))

    def test_graph_multiplicity(self):
        typ=dict(kind=0,kernel="topk",grid=[1,1,1],block=[32,1,1],shared=0)
        row=dict(typ,grid=[2,1,1])
        self.assertEqual(difference([row,typ,typ],[typ,row]),[typ])
        with self.assertRaises(AssertionError):
            difference([row],[typ])
        with self.assertRaises(AssertionError):
            difference([row],[row,row])
