"""Unit tests for source attribution and finite-budget comparisons."""
from itertools import permutations
import unittest

from .origin import indices, score, allocate, source_checks, ORDERS


def inputs():
    alarm=[0,1,1,0]
    truth=[0,0,1,1]
    return {j:dict(dev=0,alarm=a,harmed=t,seconds0=(j+2)**2)
            for j,(a,t) in enumerate(zip(alarm,truth))}


class ReuseTests(unittest.TestCase):
    def test_mapping(self):
        rows=source_checks()
        self.assertEqual(len({row["id"] for row in rows}),60)
        self.assertEqual(indices("1,3,5-7"),[1,3,5,6,7])
        for bad in ("1-4,4","7-4","1-3,0","-1"):
            with self.assertRaises(AssertionError):
                indices(bad)

    def test_untestable(self):
        for random in (True,False):
            z=score(inputs(),[],0,random)
            self.assertEqual((z["miss"],z["seconds"],z["alarm"]),(1,0,0))
            # Only an unsupported alarm in the candidate set. The PR is harmful elsewhere.
            z=score(inputs(),[1],1,random)
            self.assertEqual((z["hit"],z["false"],z["located"],z["unconfirmed"]),(1,0,0,1))
            self.assertEqual(z["covered"],0)

    def test_weighted_permutations(self):
        cells=inputs()
        for pool in ([1,2,3],[0,1],[2,0],[0,1,2,3]):
            for k in range(len(pool)+1):
                z=score(cells,pool,k,True)
                fixed=[score(cells,p,k,False) for p in permutations(pool)]
                for name in z:
                    if name!="order":
                        self.assertAlmostEqual(z[name],sum(v[name] for v in fixed)/len(fixed))

    def test_budget(self):
        cells=inputs()
        for j,r in cells.items():
            r.update(minimum=j+1,maximum=j+1,extremes=j+1,boundary=j+1,path=j+1)
        cells[4]=dict(dev=1)
        p=dict(id="any",pr="one",primary=1,harm=1,source="proxy",n_held=4,url="link",series="new")
        for js in ({4},{4,1},{4,1,2,3}):
            out=list(allocate(p,cells,js))
            self.assertEqual(len(out),len(ORDERS)*3)
            for r in out:
                self.assertEqual(r["scheduled"],min(len(js)-1,int(r["cap"]) if r["cap"]!="all" else 4))
                self.assertNotIn("4",r["order"])


if __name__=="__main__":
    unittest.main()
