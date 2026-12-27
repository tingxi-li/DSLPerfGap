"""Offline unit tests on synthetic numbers only. No stored observations."""
import unittest

from .transport_design import ARMS, CHECKS, GRIDS, order, SMOKE, TASK
from .transport_report import decision,moments,summarize,tests as checks


class Transport(unittest.TestCase):
    def test_grids(self):
        self.assertEqual(set(TASK),set(SMOKE))
        self.assertEqual(sum(GRIDS.values()),71)
        for i in TASK:
            seen=[]
            for r in (0,1,2):
                rows=order(i,r)
                self.assertEqual(len(rows),GRIDS[i])
                all_ids={int(x["index"]) for x in rows}
                self.assertEqual(all_ids,set(range(GRIDS[i])))
                self.assertTrue(set(SMOKE[i])<=all_ids)
                seen.append(rows[0]["name"])
            self.assertEqual(len(set(seen)),1)

    def trial(self,times,failed=False,exact=True,development=False,harm=True):
        original=dict(name="dummy",dev=int(development),harmed=int(harm),
                      ratio0=.8,ratio1=2,ratio2=2,lower=1.8)
        records=[]
        for j in range(3):
            x=dict(zip(ARMS,([t]*31 for t in times),strict=True))
            test=[dict(comparison=c,valid=not(failed and c=="before" and j==0),
                       tests=[dict(passed=not(failed and c=="before" and j==0),
                                   max_abs_error=0.0 if exact or c!="after" else 1e-7) for _ in range(10)])
                  for c in CHECKS]
            records.append(dict(id=8,pr=6818,index=int(not development),name="dummy",
                                old="before",new="after",run=j,**checks(test),**moments(x)))
        return summarize(original,records)

    def test_change_of_origin(self):
        row=self.trial([10,20,15,15,15])
        self.assertEqual(row["origin"],"task")
        self.assertAlmostEqual(row["transfer"],.5)
        self.assertEqual(row["before"],1.5)
        self.assertEqual(row["after"],.75)
        row=self.trial([10,20,15,30,15])
        self.assertEqual(row["both_loss"],1)
        self.assertEqual(row["transfer"],1)

    def test_within_block_not_ratio_of_medians(self):
        # Both marginal latency ratios have median one. In 20/31 pairs
        # the relative effect doubles, so its median must be two.
        row=moments(dict(old=[1]*31,new=[.5]*10+[1]*21,prior=[1]*31,
                         merged=[1]*10+[2]*10+[.25]*11,aa=[1]*31))
        self.assertEqual(row["task_ratio"],1)
        self.assertEqual(row["git_ratio"],1)
        self.assertEqual(row["transfer"],2)

    def test_origin_difference(self):
        dev=self.trial([10,8,10,8,10],development=True)
        selected=self.trial([10,15,10,15,10],exact=False)
        pr=decision([dev,selected])
        self.assertEqual(pr["primary_path"],1)
        self.assertEqual(pr["exact_path"],0)
        self.assertEqual(pr["stable_path"],1)
        selected=self.trial([10,15,10,15,10],failed=True)
        pr=decision([dev,selected])
        self.assertEqual(pr["task_admit"],0)
        self.assertEqual(pr["git_admit"],0)
        self.assertEqual(pr["primary_n"],0)
        self.assertEqual(selected["origin"],"excluded")

    def test_stability(self):
        dev=self.trial([100,80,100,80,101],development=True)
        selected=self.trial([10,20,10,20,11])
        self.assertEqual(decision([dev,selected])["stable_path"],1)
        unstable=self.trial([10,20,10,20,12])
        self.assertEqual(decision([dev,unstable])["stable_path"],0)
        self.assertEqual(decision([dev,unstable])["primary_path"],1)
        nodev=self.trial([100,80,100,95,100],development=True)
        self.assertEqual(decision([nodev,selected])["primary_path"],0)
        self.assertEqual(decision([nodev,selected])["primary_overlap"],1)
