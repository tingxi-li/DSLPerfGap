"""Offline controls for scope, input edits and budget orders."""
from collections import Counter
from unittest import TestCase

from .neighbors_design import (EDITS, FRAME, PUBLIC, axes, construct, input_seed,
                               key, proposed, schedule, FIELDS, read, GRID)
from .neighbors_budget_design import schedules, POLICIES, verify


class Neighbors(TestCase):
    def test_frame(self):
        rows=read(GRID)
        self.assertEqual(len(FRAME),17)
        self.assertEqual(Counter(t["frame"] for t in rows if t["overlap"]=="public"),PUBLIC)
        self.assertEqual(Counter(t["overlap"] for t in rows),dict(public=171,new=2271,held=9,other=4))
        self.assertEqual(len(read(EDITS)),3668)
        self.assertEqual(len({(p,r,input_seed(p,r)) for p in FRAME for r in range(4)}),68)
        self.assertEqual(len({input_seed(p,r) for p in FRAME for r in range(4)}),68)

    def test_edit_only_one_integer(self):
        seen=set()
        for p in FRAME:
            work,edges,grid=construct(p)
            self.assertEqual(len(set(map(key,work))),len(grid))
            self.assertEqual(list(range(len(grid))),sorted(x["index"] for x in schedule(p,0)))
            expected={t["index"] for t in grid if t["overlap"]!="public"}
            self.assertEqual({r["target"] for r in edges if r["status"]=="test"},expected)
            for edge in edges:
                a=work[edge["index"]]
                k=edge["axis"]
                self.assertEqual(proposed(a,k)[edge["action"]],edge["value"])
                if edge["status"]!="test":
                    continue
                b=work[edge["target"]]
                self.assertEqual(axes(b),dict(axes(a),**{k:edge["value"]}))
                self.assertNotEqual(axes(a)[k],axes(b)[k])
                if edge["action"] in ("plus","minus"):
                    seen.add((p,edge["target"]))
                    self.assertEqual(abs(axes(a)[k]-axes(b)[k]),1)
                for v in FIELDS[FRAME[p]].split():
                    if v not in ("shape","extra","out",k):
                        self.assertEqual(a[v],b[v])
        self.assertEqual(len(seen),967)

    def test_restrictions(self):
        for x in construct(78409)[0]:
            self.assertTrue(x["k"]>1 and x["n"]>x["k"]*4)
        for x in construct(40941)[0]:
            self.assertEqual(x["m"],1)
        self.assertEqual(min(x["n"] for x in construct(40941)[0]),6667)
        for p in (40941,45312):
            for x in construct(p)[0]:
                self.assertTrue(x["n"]<128 or 4*x["k"]<3*x["n"])
        for x in construct(72225)[0]:
            if x["mode"]==1:
                self.assertEqual(x["m"],1)
        for x in construct(46170)[0]:
            self.assertEqual(x["n"]%8,0)

    def test_order(self):
        verify()
        for p in FRAME:
            _,a,n=schedules(p)
            self.assertEqual(tuple(a),POLICIES)
            self.assertEqual(a["maximum"],a["minimum"][::-1])
            if not n:
                self.assertEqual(a["path"],a["extremes"])
