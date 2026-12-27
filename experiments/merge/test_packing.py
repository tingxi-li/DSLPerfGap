import unittest
import numpy as np

from .packing_check import timing
from .packing_design import ARMS,N,PATTERNS,ROUNDS,T,W,factorial,pack,profiles,sequence
from .packing_report import aggregate,rates,scores,summary


class AssignmentTests(unittest.TestCase):
    def test_dispatch(self):
        for r in range(3):
            self.assertCountEqual(sequence(r),factorial())
        for q in factorial():
            stamps=profiles(q)
            for key,z in stamps.items():
                self.assertEqual(z["old_blocks"],2048)
                self.assertEqual(z["new_loops"],N//q["d"]*((q["h"]+31)//32))
                if q["d"]==1:
                    self.assertEqual(z["counts"],stamps[PATTERNS[0]]["counts"])
            if (q["m"],q["d"])==(4,16):
                self.assertEqual([(z["old_warps"],z["new_warps"]) for z in stamps.values()],
                                 [(2048,2048),(32768,2048),(2048,32768),(32768,32768)])
                self.assertEqual([z["new_blocks"] for z in stamps.values()],[128,2048,2048,2048])

    def test_coordinates(self):
        for d in (1,2,16,32):
            q=next(q for q in factorial() if q["m"]==4 and q["d"]==d)
            for key in PATTERNS:
                v=pack(q,key)
                for t in (0,1,15,16,31):
                    for j in (0,63):
                        for k in (0,1,2,15,16,31,32,128,256,511):
                            r=t if key.startswith("rot") else 0
                            active=k//(T//d)==r%d if key.endswith("packed") else k%d==r%d
                            self.assertEqual(v[t*W+j*T+k],int(active)*q["h"])

    def test_effects(self):
        # Positive internal control: no old effects, exactly one 2x interaction.
        samples={p:{k:[1.+(k=="new" and p==PATTERNS[3])]*ROUNDS for k in ARMS} for p in PATTERNS}
        plan=[[p,k] for p in PATTERNS for k in ARMS]
        t=dict(kind="time",prep="evict",wall_s=1,order=[plan]*ROUNDS,samples=samples)
        v=timing(t)
        interactions=[x["ratio"] for x in rates(v) if x["factor"]=="interaction"]
        self.assertEqual(interactions,[1,2,2])
        z=list(scores(v))[-1]
        u=aggregate([dict(z,run=i) for i in range(3)],True)
        self.assertEqual((u["strict_harm"],u["harm2"]),(1,0))
        t["order"][0][0]=t["order"][0][2]
        with self.assertRaises(AssertionError):
            timing(t)
