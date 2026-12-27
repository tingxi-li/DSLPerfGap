"""P. CPU-only checks on site selection, margins and quality filtering."""
import unittest

import numpy as np

from .gat_check import result,scopes
from .gat_design import arms,counters,grid,phases
from .gat_report import confirm


class CoraTests(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(sum(len(arms(p)) for q in grid() for p in phases(q)),188)
        for p in ("csr","module","coo"):
            for q in grid():
                self.assertEqual(counters(p,"old")[0],len(scopes(q,p)))
        ptr=counters("csr","ptr")
        soft=counters("csr","soft")
        self.assertEqual(ptr[2]&soft[2],0)
        self.assertEqual(ptr[2]|soft[2],4095)
        self.assertEqual(ptr[2],ptr[3])
        self.assertEqual(counters("coo","new"),[0]*4)

    def test_margins(self):
        def rows(f):
            a=np.ones(31)*10.
            return [dict(run=i,valid=1,old_first_ratio=f,old_last_ratio=f,**result(a,a*f)) for i in range(3)]
        noise=rows(1.)
        comp=rows(1.015)
        z=confirm(comp,noise)
        self.assertTrue(z["slow"] and z["within2"] and not z["within1"])
        comp[2]["valid"]=0
        self.assertEqual(confirm(comp,noise),dict(valid=0))

    def test_inconclusive(self):
        z=np.ones(31)*10.
        w=np.linspace(8.0,12.0,31)
        a=[dict(run=i,valid=1,old_first_ratio=1.,old_last_ratio=1.,**result(z,w)) for i in range(3)]
        x=confirm(a,a)
        self.assertFalse(x["within5"] or x["fast"] or x["slow"])
