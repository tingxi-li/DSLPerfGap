"""Graph axes, real document coverage and paired grid by width interaction."""
from collections import Counter
import unittest

from .decode_split_design import (BASE,CROSSED,LENGTHS,MODELS,NORMAL,PAGE,REPEATS,SIZES,
                                  coverage,points,schedule,setting,variants)
from .decode_split_report import compare,direction,passes,stable,summarize,times


class TestSplitWorkloads(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(coverage(4096,64)["used"],64)
        self.assertEqual(coverage(4097,64)["used"],33)
        self.assertEqual(coverage(257,4)["used"],3)
        self.assertEqual(sum(len(variants(n)) for n in LENGTHS),111)
        for n in LENGTHS:
            for s in SIZES:
                g=coverage(n,s)
                observed=[len(range(i*g["width"],min(g["pages"],(i+1)*g["width"]))) for i in range(s)]
                self.assertEqual(sum(observed),g["pages"])
                self.assertEqual(sum(t>0 for t in observed),g["used"])
                self.assertEqual(len(range(0,n,PAGE)),g["pages"])
                self.assertEqual(max(observed),g["width"])
            if n<=4*PAGE:
                for (grid,width),arm in CROSSED.items():
                    props=setting(n,arm)
                    self.assertEqual((props["s"],props["grid"],props["read"]),(64,grid,width))
                    self.assertEqual(props["used"],props["pages"])
            else:
                self.assertEqual(variants(n),NORMAL)
                with self.assertRaises(AssertionError):
                    setting(n,"read")

    def test_requests(self):
        for k in MODELS:
            z=list(points(k))
            self.assertEqual(tuple(t["n"] for t in z),LENGTHS)
            self.assertEqual(tuple(t["n"] for t in z if t["index"]<100),BASE)
            for r in range(3):
                full=schedule(k,r)
                preview=schedule(k,r,True)
                self.assertEqual([(t,requests[:1]) for t,requests in full],preview)
                self.assertEqual(len({t["index"] for t,i in full}),12)
                self.assertTrue(all(sorted(i)==list(range(5)) for t,i in full))

    def test_stability(self):
        self.assertTrue(stable(dict(ratio=1.14,delta=.49)))
        self.assertFalse(stable(dict(ratio=.91,delta=-.5)))
        self.assertTrue(stable(dict(ratio=1/1.05,delta=-1.1)))
        self.assertEqual(direction(True,False,.6,.6,.5),"unstable")
        self.assertEqual(direction(True,True,.5,.6,.5),"unresolved")

    def test_factorial(self):
        table=[]
        for n in LENGTHS:
            for copies in REPEATS:
                for r in range(3):
                    for i in range(5):
                        x={k:[t]*31 for k,t in dict(old=10,aa=10,undo=10,s8=10.1,s16=10.5,
                            s32=11,new=13,bb=13,few=11,read=10.25,both=10).items() if k in variants(n)}
                        table.append(dict(samples=x,n=n,copies=copies,request=i,run=r,model="demo",valid=1))
        out=list(summarize(list(passes([u for t in table for u in compare(t)]))))
        self.assertEqual(len(list(times(table,out))),222)
        x={v["contrast"]:v for v in out if v["copies"]==16 and v["n"]==65}
        self.assertEqual(x["interaction"]["delta"],1.75)
        self.assertEqual(x["grid_at64"]["delta"],2.)
        self.assertEqual(x["grid_at4"]["delta"],.25)
        self.assertEqual(x["read_at64"]["delta"],2.75)
        self.assertEqual(x["read_at4"]["delta"],1.)
        self.assertEqual(x["change"]["relative"],"slower")
        self.assertEqual(x["old_dup"]["sign"],"inside")
        self.assertEqual(x["grid_at4"]["half"],"inside")
        self.assertEqual(x["grid_at4"]["sign"],"higher")
        self.assertEqual(Counter(z["contrast"] for z in out)["interaction"],10)
