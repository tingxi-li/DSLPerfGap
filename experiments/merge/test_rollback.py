from collections import Counter,defaultdict
from unittest import TestCase

import numpy as np

from .rollback_design import repository,enlarged,grid,verify
from .rollback_report import expected


class Repair(TestCase):
    def test_repo(self):
        self.assertEqual(verify(),156)
        counts=repository()
        self.assertEqual(len(counts["old"]),9)
        self.assertEqual(sum(counts["new"].values()),12)
        self.assertEqual(len(counts["new"]),11)
        self.assertEqual(len(counts["fix"]),17)
        cases=grid()
        self.assertEqual(sum(1 for p in cases if p["public"]),18)

    def test_representation(self):
        for s,r in repository()["new"]:
            (a,u),(b,v)=enlarged(s,r)
            x=np.arange(np.prod(s),dtype=np.float32).reshape(s)
            self.assertEqual(a,s)
            self.assertEqual(v,r)
            tiled=np.tile(x,tuple(m//n for m,n in zip(b,s)))
            self.assertTrue(np.array_equal(np.tile(x,u),np.tile(tiled,v)))

    def test_transitions(self):
        edges=defaultdict(list)
        for p in grid():
            if p["src"]=="edge":
                edges[p["pair"]].append(p)
            if p["src"]=="align":
                self.assertEqual(p["vector"],(4,1,2)[p["offset"]])
        self.assertEqual(len(edges),18)
        for a,b in edges.values():
            self.assertEqual((a["blocks"],b["blocks"]),(127,128))
            self.assertEqual(expected(a,"fix")[0],"output")
            self.assertEqual(expected(a,"new"),("input",127))
            self.assertEqual(expected(b,"fix"),("input",128))
            self.assertEqual(a["vector"],b["vector"])

    def test_off_policy(self):
        for p in grid():
            self.assertEqual(expected(p,"aa"),expected(p,"old"))
            if p["stratum"]!="general":
                self.assertEqual(expected(p,"from_input"),expected(p,"new"))
                self.assertEqual(expected(p,"from_output")[0],"output")
                self.assertEqual(expected(p,"fix"),expected(p,"from_"+p["selected"]))
