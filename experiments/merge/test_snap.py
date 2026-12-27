"""O. No torch, external graph or GPU is needed for these tests."""
import unittest

import numpy as np

from .snap_check import COUNT,CONTRASTS,summarize
from .snap_design import counts,describe,design,grid,sequence
from .snap_report import cells,curves,profile


class SnapTests(unittest.TestCase):
    def test_schedule(self):
        z=design()
        self.assertEqual(len(z)+sum(x["use_ptr"] for x in z),COUNT)
        self.assertEqual(len({sequence(i)[0]["index"] for i in range(3)}),3)
        self.assertEqual(grid(1,1048576),grid(32,1048576))
        self.assertEqual((grid(1,4096),grid(32,4096)),(8,256))

    def test_arithmetic(self):
        for x in design():
            if x["family"]=="controlled" and (x["n"]==4096 or x["h"]==65536):
                v=counts(x)
                self.assertTrue(all(x[k]==t for k,t in describe(v).items()))
                self.assertEqual(sum(map(int,v)),4*x["n"])
                if x["mode"]=="hub":
                    self.assertEqual(int((v==3).sum()),x["h"]-4)
                    self.assertEqual(v[0],x["h"])

    def test_conservative(self):
        rows=[]
        base=np.ones(31)*10.
        for r in range(3):
            ix=sequence(r)
            for q in ix:
                for p in ("fill","ptr") if q["use_ptr"] else ("fill",):
                    for a,b in CONTRASTS[p]:
                        factor=1. if b=="aa" else 1.4
                        if q["index"]==0 and r==2:
                            factor=1.
                        z=summarize({"samples":dict(a=base,b=base*factor)},"a","b")
                        rows.append(dict(index=q["index"],run=r,phase=p,base=a,target=b,**z))
        pairs={(x["index"],x["phase"],x["base"],x["target"]):x for x in cells(rows)}
        self.assertEqual(len(list(profile(pairs))),12)
        self.assertEqual(len(list(curves(pairs))),30)
        self.assertFalse(pairs[0,"fill","old","new"]["harm"])
        self.assertTrue(pairs[1,"fill","old","new"]["robust"])
        self.assertFalse(pairs[1,"fill","old","aa"]["harm"])
