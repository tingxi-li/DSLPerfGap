import unittest

from .score_path_design import expected,TEXT
from .sdpa_internal_design import ARMS,grid,signature,order,requests_order,contrasts


def arm(q,name,hit):
    masked=1<q["q"]<q["n"]
    gqa=not masked and not q["expand"]
    count=q["layers"] if hit else 0
    calls=count if name!="stock" else 0
    trace=dict(explicit=0,layers=q["layers"],queries=q["heads"],keys=q["kv"] if gqa else q["heads"],
               gqa=int(gqa),masked=masked,causal=q["q"]==q["n"],calls=calls)
    stock=dict(missing=0,nodes=336,geometry={"x":count} if count else {},other="1"*64,
               routes={"persistent":count} if count else {})
    row=stock.copy()
    if calls:
        row["routes"]=expected(name,q)
    return q,name,trace,row,stock


class TestNativeAttention(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(grid()),8)
        self.assertEqual(len(ARMS),11)
        self.assertEqual(len(set(contrasts())),12)
        for a,b,p in contrasts():
            self.assertIn(a,ARMS)
            self.assertIn(b,ARMS)
            self.assertEqual(TEXT[a[0]],p)
        for i in range(3):
            self.assertEqual(sorted(t["index"] for t in order(i)),list(range(8)))
            self.assertTrue(all(sorted(requests_order(i,j))==[0,1,2] for j in range(8)))

    def test_connect(self):
        for q in grid():
            for a in ARMS:
                for hit in (True,False):
                    z=signature(*arm(q,a,hit))
                    self.assertEqual(z["hits"],q["layers"]*int(hit))

    def test_expansion(self):
        original,expanded=grid()[5:7]
        self.assertEqual((original["q"],expanded["q"]),(1025,1025))
        for t in ("a_aa","b_new"):
            _,_,trace,plan,stock=arm(original,t,True)
            with self.assertRaises(AssertionError):
                signature(expanded,t,trace,plan,stock)

    def test_broken_hook(self):
        q=grid()[5]
        for t in ("a_new","b_first"):
            args=arm(q,t,True)
            args[2]["calls"]=0
            with self.assertRaises(AssertionError):
                signature(*args)
            args=arm(q,t,True)
            args[3]["routes"]={"register":q["layers"]}
            with self.assertRaises(AssertionError):
                signature(*args)
