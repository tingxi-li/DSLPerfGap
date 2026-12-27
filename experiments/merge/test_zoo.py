"""Offline tests for the frame, per-site substitutions and bound input panel."""
from collections import Counter
from unittest import TestCase

from .zoo_assets import MODELS,verify
from .zoo_design import SITES,arms,choices,encode,position,menu,order,schedule
from .zoo_profile_report import record
from .zoo_inputs import REPS,identity,requests


class PublicGraphs(TestCase):
    def test_census(self):
        panel=verify()
        self.assertEqual(len(panel),184)
        self.assertEqual(len(set(r["file"] for r in panel)),181)
        self.assertEqual([sum(int(r[k]) for r in panel) for k in ("Tile","OneHot","GatherElements")],
                         [48,3,0])
        self.assertEqual(len(list(schedule())),21)

    def test_bitmap(self):
        self.assertEqual(choices("first",4),[1,0,0,0])
        self.assertEqual(choices("last",6),[0,0,0,0,0,1])
        self.assertEqual(choices("old",6),choices("aa",6))
        for i in MODELS:
            for name in arms(i)[1:]:
                modes=choices(name,SITES[i])
                bits=encode(modes)
                self.assertEqual([(bits>>(2*j)) & 3 for j in range(len(modes))],modes)

    def test_shapes(self):
        p=position([4,1,8,3,256,65536,0,0,1,1,256,0,0,0,0,0,1,256,1,0,0,0,0,0,1,2,1])
        self.assertEqual(p["out"],[1,256,256])
        x=dict(inputs=[{"int64":[1,1,256]},{"int64":[3]}],outputs=[{"int64":[1,256,256]}],
               op="Tile",ep="CUD",name="a")
        self.assertEqual(record(x)["expansion"],1)
        x["outputs"]=[x["inputs"][0]]
        self.assertEqual(record(x)["identity"],1)
        x["outputs"]=[{"int64":[1,256,257]}]
        with self.assertRaises(AssertionError):
            record(x)

    def test_panel(self):
        self.assertEqual(len(requests()),840)
        for i in MODELS:
            for r in range(3):
                sequence=order(i,r)
                self.assertEqual(len(set(sequence)),REPS*len(menu(i)))
                self.assertEqual(set(c for c in Counter((b,s) for b,s,j in sequence).values()),{REPS})
            b=max(x[0] for x in menu(i))
            ids=[x["data"] for r in range(3) for j in range(REPS) for x in identity(i,r,j,b)]
            self.assertEqual(len(set(ids)),b*REPS*3)
