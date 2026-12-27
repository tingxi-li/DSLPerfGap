"""Compare the event calculation with a list-by-list replay before the forward control."""
from random import Random
import unittest

from .check_topk_guard import windows
from .topk_guard_report import predicted,prefix,N,K,WIDTH,TRIGGER


class TestGuard(unittest.TestCase):
    def test_kth_tail(self):
        # Construct a sentinel with four previous entries at the start.
        order=list(range(N))
        moves=[j for j in range(0,TRIGGER,WIDTH)][4:]
        assert len(moves)==10
        for n,j in enumerate(moves):
            pair=TRIGGER if n==0 else 5000+n
            order[pair],order[j]=order[j],order[pair]
        self.assertEqual(sorted(order),list(range(N)))
        slot,y=predicted(order)
        self.assertEqual(slot,0)
        self.assertNotEqual(y,order[:K])
        self.assertEqual((y,slot),windows(order,True))
        self.assertEqual(predicted(order,False),(-1,order[:K]))

    def test_random_order(self):
        slots=[]
        r=Random(31721)
        for _ in range(20):
            order=r.sample(range(N),N)
            slot,w=predicted(order)
            self.assertEqual((w,slot),windows(order,True))
            slots.append(slot)
        self.assertTrue(any(q>0 for q in slots))
        self.assertIn(-1,slots)

    def test_prefix(self):
        a=list(range(N))
        b=a.copy()
        b[0],b[2400]=b[2400],b[0]
        self.assertNotEqual(prefix(a),prefix(b))
        b=a.copy()
        b[-1],b[-2]=b[-2],b[-1]
        self.assertEqual(prefix(a),prefix(b))


if __name__=="__main__":
    unittest.main()
