from copy import deepcopy
from unittest import TestCase
from . import greedy_plan as g
from . import greedy_report as rep
from .light_decisions import measure


def simulated():
    records=[]
    for r in range(3):
        for key in g.KEYS:
            for case in g.plan(key,r):
                for name in g.PHASES:
                    old=1000 if name in g.MODEL else 60
                    gap=-30 if case["prefix"] else -4
                    new=old+gap if name!="producer" else old
                    samples={"old":[old]*31,"aa":[old]*31,"new":[new]*31}
                    records.append(dict(**case,phase=name,run=r,valid=1,**measure(dict(samples=samples))))
    return records


class GreedyReport(TestCase):
    def test_complete(self):
        outcome=rep.analyze(simulated())
        self.assertEqual(len(outcome["cells"]),210)
        self.assertEqual(len(outcome["matches"]),30)
        self.assertEqual(len(outcome["predictions"]),600)
        self.assertEqual(len(outcome["overview"]),120)
        for row in outcome["matches"]:
            self.assertEqual(row["producer_label"],"bounded")
            expect="gain" if row["context"]=="decode" else "bounded"
            self.assertEqual(row["outcome1"],expect)
            self.assertLess(row["cold_error"],1e-10)
        for row in outcome["overview"]:
            if row["method"]=="cold" and row["margin"]==1:
                self.assertEqual(row["settings"],row["correct"])

    def test_forecast_independent(self):
        original=simulated()
        different=deepcopy(original)
        for row in different:
            if row["run"]==0:
                if row["phase"]=="full":
                    row["old_after"]=13000
                    row["old_ratio"]=13
                    row["old_delta"]=12000
            else:
                row.update(measure(dict(samples={"old":[20]*31,"aa":[20]*31,"new":[40]*31})))
        trials=[rep.analyze(a)["predictions"] for a in (original,different)]
        self.assertEqual([q["estimate"] for q in trials[0]],[q["estimate"] for q in trials[1]])
        self.assertNotEqual([q["error"] for q in trials[0]],[q["error"] for q in trials[1]])

    def test_control_fields(self):
        one=measure(dict(samples={"old":[100]*31,"aa":[101]*31,"new":[180]*31}))
        self.assertEqual(one["control_ratio"],1.01)
        self.assertEqual(one["control_delta"],1.)
        self.assertEqual(one["aa_ratio"],180/101)
        self.assertEqual(one["aa_delta"],79.)

    def test_no_replacement(self):
        trials=simulated()
        trials[7]["valid"]=0
        outcome=rep.analyze(trials)
        self.assertEqual(len(outcome["matches"]),30)
        self.assertEqual(sum(t["valid"] for t in outcome["matches"]),29)
        self.assertEqual(len(outcome["predictions"]),580)
