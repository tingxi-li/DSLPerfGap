import unittest

import numpy as np

from .chain_design import ARMS,BLOCKS,PHASES,length,workload
from .chain_check import plan,values
from .chain_report import ALL,aggregates,compare,join,panel
from .graph_report import by


class ChainTests(unittest.TestCase):
    def test_panel(self):
        q=[u for s in ("aten","lm","lanes") for u in workload(s)]
        self.assertEqual(len(q),391)
        self.assertEqual(sum(t["dev"] for t in q),23)

    def test_schedule(self):
        order=[[(ph,k) for ph in PHASES for k in ARMS] for _ in range(BLOCKS)]
        z=dict(kind="time",order=order,samples=dict.fromkeys(PHASES),wall_s=1.)
        self.assertEqual(plan(z)["cold1"][0],list(ARMS))
        order[-1][1]=order[-1][0]
        with self.assertRaises(AssertionError):
            plan(z)

    def test_units(self):
        order=[ARMS if i%2 else ARMS[::-1] for i in range(BLOCKS)]
        measured=[]
        for ph in ALL:
            n=1 if ph=="original" else length(ph)
            x=np.ones(BLOCKS)*10*n
            gain=values(ph,dict(old=x,aa=x,new=x*.5),order)
            alarm=values(ph,dict(old=x,aa=x,new=x*1.4),order)
            self.assertEqual(alarm["delta"],4)
            for i in range(17):
                for r in range(3):
                    measured.append(dict(study="lm",pr=1,op="example",index=i,run=r,dev=int(i==0),
                                         ip=0,valid=1,phase=ph,**(alarm if i else gain)))
        cells=list(compare(measured))
        self.assertEqual(len(list(join(cells))),17)
        panels=[panel(g) for g in by(cells,("phase",)).values()]
        table=list(aggregates(cells,panels))
        self.assertEqual(len(table),40)
        self.assertTrue(all(t["robust"]==16 and t["robust_prs"]==1 for t in table))
