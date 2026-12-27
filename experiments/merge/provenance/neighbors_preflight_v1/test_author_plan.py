from collections import Counter
from unittest import TestCase

from .author_order_design import ROUNDS, FRAME, RULES, verify, task, jobs, arms
from .neighbors_design import HERE, input_seed, read


class Orders(TestCase):
    def test_prefix(self):
        data=verify()
        earlier={input_seed(p,r) for p in FRAME for r in range(4)}
        positions={(int(t["pr"]),int(t["index"])):t for t in read(HERE/"neighbors_order.csv")}
        self.assertEqual(len(data),17*8*3)
        self.assertEqual(Counter(t["rule"] for t in data),dict.fromkeys(RULES,51))
        self.assertEqual(len({t["draw"] for t in data}),51)
        self.assertFalse({t["draw"] for t in data}&earlier)
        for t in data:
            for j,k in enumerate(("first","second"),1):
                ranks=positions[t["pr"],t[k]]
                if t["rule"]!="uniform":
                    self.assertEqual(int(ranks[t["rule"]]),j)

    def test_matched_order(self):
        seen={}
        for r in ROUNDS:
            self.assertEqual(set(jobs(r)),{(p,policy) for p in FRAME for policy in RULES})
            for p in FRAME:
                public=set()
                for policy in RULES:
                    plan=task(p,r,policy)
                    idx=[x["index"] for x in plan]
                    self.assertEqual(len(idx),len(set(idx)))
                    self.assertEqual(sorted(idx[:-2]),list(range(len(idx)-2)))
                    public.add(tuple(idx[:-2]))
                    for i in idx:
                        seed=arms(p,r,i)
                        self.assertEqual(seen.setdefault(seed,(p,r,i)),(p,r,i))
                self.assertEqual(len(public),1)
