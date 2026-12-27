from itertools import combinations
import unittest
from .opportunities import partition,pdf


class WorkloadMenus(unittest.TestCase):
    def test_reference_sets(self):
        for n in range(1,9):
            for g in range(n+1):
                for h in range(n-g+1):
                    menu=["gain"]*g+["harm"]*h+["other"]*(n-g-h)
                    for k in range(1,n+1):
                        values=list(combinations(menu,k))
                        counts=[0,0,0]
                        for x in values:
                            counts[2 if "harm" in x else 0 if set(x)=={"gain"} else 1]+=1
                        self.assertEqual(tuple(i/len(values) for i in counts),partition(n,g,h,k))

    def test_independent_draws(self):
        self.assertEqual(pdf([1.,.5,0.,.5]),[0.,.25,.5,.25,0.])
        self.assertEqual(partition(7,6,1,7),(0.,0.,1.))


if __name__=="__main__":
    unittest.main()
