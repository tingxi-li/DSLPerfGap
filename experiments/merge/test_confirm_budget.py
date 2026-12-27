from itertools import combinations
from math import comb
from unittest import TestCase

from .confirm_budget import compare,menu,random_hit


def point(i,r,d,label=0,absolute=0):
    return dict(index=i,ratio0=r,delta0=d,harmed=label,harm2=absolute)


class ConfirmationTests(TestCase):
    def test_screen_order_is_label_blind(self):
        data=[point(5,1.30,20,1,1),point(8,2.50,10),point(3,2.50,10,1)]
        order=menu(data,"relative")
        self.assertEqual(order,dict(ratio=[3,8,5],delta=[5,3,8]))
        only=[{k:z[k] for k in ("index","ratio0","delta0")} for z in data]
        self.assertEqual(order,menu(reversed(only),"relative"))

    def test_choice_and_cost(self):
        data=[point(1,1.5,40),point(2,1.7,17,1,1),point(3,1.3,2,1)]
        first={q["policy"]:q for q in compare(data,"relative") if q["budget"]==1}
        self.assertEqual(first["ratio"]["located"],1)
        self.assertEqual(first["delta"]["skipped"],1)
        self.assertAlmostEqual(first["uniform"]["located"],2/3)
        second=list(compare(data,"plus2"))
        self.assertTrue(all(r["alerts"]==2 and r["confirmed"]==1 for r in second))
        self.assertTrue(all(r["extra"]==4 and r["located"]==1 for r in second if r["budget"]==2))

    def test_exact_uniform(self):
        for n in range(7):
            for m in range(n+1):
                for cap in range(n+2):
                    seq=list(combinations(range(n),min(cap,n)))
                    self.assertEqual(len(seq),comb(n,min(n,cap)))
                    found=sum(any(i<m for i in order) for order in seq)
                    self.assertAlmostEqual(random_hit(n,m,cap),found/len(seq))

    def test_missing_and_unsupported_alerts(self):
        data=[point(1,1.20,20,1,1),point(2,1.5,2)]
        for r in compare(data,"relative"):
            self.assertEqual((r["harm"],r["signaled"],r["false"]),(1,1,0))
            self.assertEqual((r["no_signal"],r["unverifiable"],r["skipped"]),(1,1,0))
            self.assertEqual(r["extra"],2)
        for r in compare(data,"plus2"):
            self.assertEqual((r["harm"],r["no_signal"],r["extra"]),(1,1,0))
        for r in compare(data[1:],"relative"):
            self.assertEqual((r["harm"],r["false"],r["unverifiable"]),(0,1,1))
