"""The forecast uses the old deployment and external costs only."""
import unittest
from .address_transfer import amount, collapse, counts, outcome, predict


class Transfer(unittest.TestCase):
    def make(self,k,n,off):
        return dict(shape=(k,n),contiguous=True,postmod=0,wmod=off,bmod=0)

    def test_counts(self):
        x=counts([self.make(1,64,0),self.make(4,64,2),self.make(2,128,0),self.make(10,12,1)])
        self.assertEqual((x["calls"],x["rows"],x["elements"]),(2,14,376))
        self.assertEqual((x["first"],x["widest"],x["largest"]),(0,1,1024))

    def test_activation(self):
        z=self.make(1,32,0)
        z.update(contiguous=False,postmod=0,bmod=1)
        self.assertEqual(amount(z),(1,1,32))
        z.update(postmod=1)
        with self.assertRaises(AssertionError):
            amount(z)

    def trial(self,status="slower",stable="1"):
        t=dict(arch="t",positive=1,model="test",family="toy",batch=1,old0=100,
               **counts([self.make(4,32,0),self.make(2,32,1)]))
        rate=dict(calls_rate=3.,rows_rate=1.,elements_rate=.02,phase="single")
        old=dict(arch="t",positive="1",total="2",measured="1",old_us0="100",stable=stable,valid="1",
                 ratio="1.04",ratio_lower="1.032",ratio_upper="1.042",delta="4",
                 direction=status,direction2=status,direction5="inside" if stable=="1" else status)
        rows=[outcome(f,old,old) for f in predict(rate,t)]
        return {r["method"]:r for r in rows}

    def test_margin_and_signed_error(self):
        q=self.trial()
        self.assertAlmostEqual(q["elements"]["predicted"],1.28)
        self.assertAlmostEqual(q["elements"]["error"],-2.72)
        self.assertEqual(q["elements"]["decision1"],"hit")
        self.assertEqual(q["rows"]["decision2"],"miss")
        self.assertEqual(q["any"]["decision5"],"unsupported")
        self.assertEqual(q["largest"]["decision1"],"miss")
        self.assertEqual(q["first"]["predicted"],0)
        self.assertNotIn("absolute",q["any"])

    def test_missingness(self):
        g=self.trial()
        z=self.trial("unstable","0")
        h=self.trial("unresolved")
        self.assertNotIn("absolute",z["zero"])
        all_rows=[]
        for i,b in enumerate((g,z,h)):
            all_rows.extend(dict(q,model=str(i)) for q in b.values())
        totals={v["method"]:v for v in collapse(all_rows)}
        a=totals["elements"]
        self.assertEqual((a["total"],a["comparable"],a["resolved1"]),(3,2,1))
        self.assertEqual((a["tie"],a["unstable1"],a["unresolved1"]),(1,1,1))
        self.assertEqual(totals["calls"]["lower"],1)
        self.assertEqual(totals["first"]["higher"],1)
        self.assertNotIn("mae",totals["any"])
