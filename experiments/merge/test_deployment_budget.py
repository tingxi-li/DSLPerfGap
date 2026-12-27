import unittest
from fractions import Fraction
from itertools import combinations, product
from statistics import mean

from .deployment_budget import (BUDGETS, POLICIES, any_target, distribution, inclusion, measure, plan)
from .deployment_sizes import record


def cases():
    return [record("first",str(i),"dummy","model",333,count,[vol],"activation")
            for i,(count,vol) in enumerate([(1,4),(1,3),(2,3),(1,3),(3,3),(1,2)])]


class DeploymentSelection(unittest.TestCase):
    def test_equal_keys(self):
        for method in POLICIES:
            for k in BUDGETS:
                blocks=plan(cases(),method,k)
                self.assertEqual(blocks,plan(cases()[::-1],method,k))
                self.assertEqual(sum(inclusion(blocks).values()),6 if k=="all" else k)
                self.assertEqual(len(inclusion(blocks)),6)

    def test_extremes_touch_same_tie(self):
        take=inclusion(plan(cases(),"extremes",5))
        self.assertEqual(take["0"],1)
        self.assertEqual(take["5"],1)
        self.assertTrue(all(take[str(i)]==Fraction(3,4) for i in range(1,5)))

    def test_uniform_tie(self):
        blocks=plan(cases(),"uniform",2)
        self.assertEqual(any_target(blocks,{"0","4"}),Fraction(9,15))
        self.assertEqual(any_target(blocks,{}),0)
        self.assertEqual(any_target(plan(cases(),"frequency",1),{"4"}),1)
        self.assertEqual(any_target(plan(cases(),"exposure",1),{"4"}),1)
        self.assertEqual(any_target(plan(cases(),"minimum",1),{"5"}),1)

    def test_exhaustive(self):
        for method in POLICIES:
            for k in BUDGETS:
                blocks=plan(cases(),method,k)
                samples=[set().union(*v) for v in product(*(combinations(ids,n) for n,ids in blocks))]
                for n in range(7):
                    for ids in combinations(map(str,range(6)),n):
                        p=mean(Fraction(bool(q.intersection(ids))) for q in samples)
                        self.assertEqual(any_target(blocks,set(ids)),p)

    def test_signal_at_another_setting(self):
        signal={str(i):dict(label=z,flag=int(i in (0,1,2)))
                for i,z in enumerate(("invalid","inside","faster","unstable","slower","unresolved"))}
        v=measure(plan(cases(),"uniform","all"),signal,"flag",2)
        self.assertEqual((v["targets"],v["covered"],v["miss_signal"],v["located"]),(1,1,1,0))
        self.assertEqual((v["selected"],v["slots"],v["picked_invalid"],v["warn_invalid"]),(8,6,1,1))
        signal["4"]["flag"]=1
        v=measure(plan(cases(),"uniform",2),signal,"flag",2)
        self.assertEqual((v["located"],v["miss_coverage"],v["miss_signal"]),(Fraction(1,3),Fraction(2,3),0))

    def test_random_counts(self):
        result=distribution([Fraction(1,2),Fraction(1,2),1])
        self.assertEqual(result,dict(pmf="0.0|0.25|0.5|0.25",q025=1,q975=3))


if __name__=="__main__":
    unittest.main()
