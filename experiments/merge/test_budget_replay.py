"""The first-alarm decomposition is exact on every small random menu."""
from itertools import permutations,product
from statistics import mean
import unittest

from .budget_portability import COUNTS,VALUES,central,pdf,select,DUPLICATE
from .budget_replay import recover


def grid(a,l):
    return [dict(index=j,dev=0,valid=1,alarm=u,harmed=v,seconds0=j+1,minimum=j+1)
            for j,(u,v) in enumerate(zip(a,l,strict=True))]


class ReviewTests(unittest.TestCase):
    def test_prefix(self):
        c=grid([1,0,1],[0,1,1])
        for j,k in enumerate(("not_selected","not_screened","stopped")):
            z=recover(c,"minimum",j+1)
            self.assertEqual(z[k],1.)
            self.assertEqual(z["located"],0.)
            self.assertEqual(z["hit"],1.)
            self.assertEqual(z["seconds"],1.)
            self.assertEqual(z["alarm_index"],0)

    def test_exact_law(self):
        for a in product((0,1),repeat=3):
            for labels in product((0,1),repeat=3):
                c=grid(a,labels)
                for k in COUNTS:
                    u=recover(c,"uniform",k)
                    all_orders=[]
                    for perm in permutations(range(3)):
                        q=[dict(z,minimum=perm[j]+1) for j,z in enumerate(c)]
                        all_orders.append(recover(q,"minimum",k))
                    for attr in VALUES:
                        self.assertAlmostEqual(u[attr],mean(q[attr] for q in all_orders))

    def test_identity(self):
        items=[dict(url=DUPLICATE,frame=x) for x in ("A","E")]
        self.assertEqual(select(items),items[:1])
        self.assertEqual(select(items,"E"),items[1:])
        self.assertEqual(select(items,None),[])

    def test_mass(self):
        probs=pdf([.5,.5,1,0])
        self.assertEqual(probs,[0.,.25,.5,.25,0.])
        self.assertEqual((central(probs,.025),central(probs,.975)),(1,3))
