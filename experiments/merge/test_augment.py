from fractions import Fraction
from itertools import combinations,product
from math import comb
from random import Random
from statistics import geometric_mean
from unittest import TestCase

from .augment import curve,enumeration,score
from .augment_sum import mean_pass,minimum


class PanelTests(TestCase):
    def test_geometric(self):
        rng=Random(32)
        for length in (1,4,22):
            base=[{"first":rng.uniform(.15,.72)} for j in range(length)]
            for _ in range(12):
                ratios=[rng.choice([.5,.75,1.,1.2,1.5,1.8,10.]) for j in range(5)]
                held=[dict(first=x,index=i,alarm=int(x>1.2),loss=rng.randrange(2)) for i,x in enumerate(ratios)]
                counts=[None,*enumeration(base,held)]
                original=[u["first"] for u in base]
                batch=mean_pass(original,ratios)
                for k,item in enumerate(curve(base,held,"first")):
                    slow=[]
                    avg=hidden=0
                    for selection in combinations(range(5),k):
                        x=original+[ratios[i] for i in selection]
                        smallest=1/geometric_mean(x)
                        slow.append(smallest)
                        ok=smallest>=1.1
                        self.assertEqual(score(x)[1],ok)
                        self.assertEqual(batch[sum(1<<i for i in selection)],ok)
                        avg+=int(not ok)
                        hidden+=int(ok and any(held[i]["alarm"] and held[i]["loss"] for i in selection))
                    self.assertAlmostEqual(min(slow),item["speed"])
                    if k:
                        self.assertEqual(counts[k]["count"],comb(5,k))
                        self.assertEqual((counts[k]["mean"],counts[k]["hidden"]),(avg,hidden))

    def test_total_ratio(self):
        rng=Random(452)
        for n,m in product((1,4),(1,2,6)):
            for _ in range(11):
                x=[rng.randrange(1,55)*.125 for _ in range(n+m)]
                y=[rng.randrange(1,55)*.25 for _ in range(n+m)]
                best,l,r,d=minimum(x,y,n)
                for k,i in enumerate(best):
                    q=min(Fraction(sum(x[:n])+sum(x[j] for j in seq))/
                          Fraction(sum(y[:n])+sum(y[j] for j in seq))
                          for seq in combinations(range(n,n+m),k))
                    self.assertEqual(q,Fraction(l[i],r[i]))
                    self.assertEqual(i.bit_count(),k)

    def test_tie_and_distinct_objectives(self):
        # At k=1 the largest row ratio, largest negative margin and
        # lowest aggregate total speed need not coincide.
        x=[110,1,103,20]
        y=[100,5,100,25]
        best,left,right,_=minimum(x,y,1)
        self.assertEqual((10*left[0]-11*right[0]),0)
        self.assertEqual(best[1],4)
        self.assertEqual(max(range(1,4),key=lambda j:y[j]/x[j]),1)
        ties=minimum([11,22,11],[10,20,10],1)
        self.assertTrue(all(10*a==11*b for a,b in zip(ties[1],ties[2])))
