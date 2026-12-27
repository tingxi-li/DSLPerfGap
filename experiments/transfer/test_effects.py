"""Run with python -m unittest experiments.transfer.test_effects."""
import unittest

import numpy as np

from .design import ROUNDS, BLOCKS, CASES, arms, pairs, spec, SCOPES, read
from .effects import Panel, Estimate, GOOD, MAYBE, NA, BAD, GAIN, LOSS, bounds, get
from .records import TABLES, identity
from . import layout


class Protocol(unittest.TestCase):
    def test_margins(self):
        self.assertEqual(Estimate(GAIN,GAIN,GAIN).below(GAIN),BAD)
        self.assertEqual(Estimate(LOSS,LOSS,LOSS).above(LOSS),BAD)
        self.assertEqual(Estimate(1,GAIN,1.10).parity(),GOOD)
        self.assertEqual(Estimate(1,.9,1.11).parity(),MAYBE)

    def test_order_and_aa(self):
        x=np.tile(np.arange(1.,32.),(3,2,1))
        x[0]=999
        x[2,1]+=20
        view=bounds(x)
        self.assertEqual(view["tails"],8)
        self.assertEqual(get(view,"joint"),Estimate(21,3,49))
        self.assertEqual(get(view,"sign"),Estimate(21,10,42))
        self.assertEqual(get(view,"ordinary"),Estimate(21,11,41))

    def test_interaction_does_not_imply_recovery(self):
        # A doubles in cost. B is unchanged. Only checking Q would be misleading.
        k="tona"
        p=pairs(k)[0]
        vals={(k,r,s,t["index"],a):np.full(BLOCKS,20.) for r in ROUNDS for s in SCOPES
              for t in spec(k) for a in arms(k,t["panel"])}
        marks={}
        for r in (1,2):
            for t in spec(k):
                for a in ["y1","y8","idle1"]:
                    blocks=t["m"]*(8 if a=="y8" else 1)
                    marks[k,r,t["index"],a]=dict(blocks=blocks,sms=min(blocks,108))
            vals[k,r,"evict",p["a"],"y8"]*=2.
        def score():
            return Panel(k,"evict",vals,marks).criterion(p,"joint")
        view=score()
        self.assertEqual((view["Q"],view["interaction"],view["component"]),(.5,GOOD,BAD))
        for r in (1,2):
            vals[k,r,"evict",p["b"],"y8"]*=.5
        self.assertEqual(score()["component"],GOOD)
        marks[k,1,p["b"],"y8"]["sms"]=16
        self.assertEqual(score()["component"],NA)
        marks[k,1,p["b"],"y8"]["sms"]=108
        vals[k,2,"evict",p["b"],"aa"]+=4.
        self.assertEqual(score()["component"],NA)

    def test_probe_sm_and_slots(self):
        k="locus"
        a,b=[spec(k)[pairs(k)[0][end]] for end in ("a","b")]
        for t,expected in [(a,4/32),(b,1/32)]:
            h=layout.payload(t,"p4")
            self.assertEqual(np.count_nonzero(h)/h.size,expected)
        k="ort"
        t=spec(k)[pairs(k)[0]["b"]]
        for key,n in (("y1",16),("idle1",16),("y8",128)):
            self.assertEqual(np.count_nonzero(layout.payload(t,key)),n)
        self.assertTrue(layout.expected(t,"y8")["zero"])
        self.assertFalse(layout.expected(t,"idle1")["zero"])

    def test_no_implicit_repeat(self):
        self.assertEqual({k for k in CASES if not identity(k)["extra"]},{"flash"})
        contrasts=read(TABLES/"transfer.csv")
        main=[r for r in contrasts if r["pair"]=="primary" and r["method"]=="joint"
              and r["absolute"]=="0" and r["scope"]=="evict" and r["test"]=="component"]
        lod=[r for r in main if r["group"].startswith("omit_") and r["group"][5:] in CASES]
        self.assertEqual(len(lod),9)
        for row in lod:
            self.assertEqual(int(row["n"]),8)
            self.assertFalse(set([row["group"][5:],"flash","goai"])&set(row["cases"].split()))


if __name__=="__main__":
    unittest.main()
