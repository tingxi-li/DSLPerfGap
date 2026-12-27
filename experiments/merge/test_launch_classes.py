from fractions import Fraction
from itertools import combinations,product
from unittest import TestCase

from .launch_classes import coverage,partition,probability,uniform


def make_event(i,g,slow=False,alarm=False,win=False):
    return dict(index=i,grid=g,proxy=g,dev=0,unknown=0,unavailable=0,changed_f=0,changed_g=0,
                loss=int(slow),alarm=int(alarm),gain=int(win),stricter=0,better=0,setup=2.,wall=3.)


class ClassTests(TestCase):
    def setUp(self):
        self.items=[make_event(1,"a",True,True),make_event(2,"a",win=True),
                    make_event(3,"b",True,True),make_event(4,"b",True,False),
                    make_event(5,"b"),make_event(6,"c",alarm=True)]

    def test_product(self):
        events,cells=coverage(self.items,"grid")
        self.assertEqual(events["joint_exact"],"2/3")
        self.assertEqual(events["loss_exact"],"5/6")
        self.assertEqual(events["alarm_exact"],"1")
        self.assertEqual(events["silent"],0)
        self.assertEqual(events["avoidable"],1)
        self.assertEqual(events["joint_example"],"2|4|6")
        self.assertEqual(events["opposite"],1)
        self.assertEqual((events["k"],events["setup"],events["mean_cost"],events["given_cost"]),(3,12,21,15))
        self.assertEqual(sum(q["n"] for q in cells),6)
        self.assertEqual(events["joint_baseline"],str(uniform(6,2,3)))

    def test_skip(self):
        events,_=coverage(self.items,"grid",dict(grid="c"))
        self.assertEqual(events["alarm_exact"],"2/3")
        self.assertEqual(events["silent"],1)
        self.assertEqual(events["k"],2)
        self.assertEqual(events["uniform_cost"],18)
        self.assertEqual(events["given_cost"],10)
        single,_=coverage(self.items[:2],"proxy",dict(proxy="a"))
        self.assertEqual((single["k"],single["joint_avg"],single["mean_cost"]),(0,0,0))
        self.assertEqual(single["silent"],1)

    def test_enumerate(self):
        for n in range(1,len(self.items)+1):
            for tag in (None,"a","b","c"):
                c=partition(self.items[:n],"grid",dict(grid=tag))
                sets=[x for f,x in c if not f]
                for flag in ("alarm","loss","gain"):
                    a=[any(q[flag] for q in group) for group in product(*sets)]
                    b=[any(q[flag] for q in group) for group in combinations(self.items[:n],len(sets))]
                    self.assertEqual(Fraction(sum(a),len(a)),probability(c,flag))
                    self.assertEqual(Fraction(sum(b),len(b)),uniform(n,sum(q[flag] for q in self.items[:n]),len(sets)))

    def test_zero(self):
        t,_=coverage(self.items,"proxy",strict=True)
        self.assertEqual((t["joint_hits"],t["affected"],t["unavailable"],t["mean_cost"]),(0,0,0,15))
        self.assertEqual(t["mixed"],0)
        self.assertEqual(t["alarm_avg"],1)
