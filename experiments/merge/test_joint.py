import unittest

from .joint_check import FAMILY
from .joint_design import draw,grid,order,verify
from .joint_report import classify
from .stats import lower_rank


class Joint(unittest.TestCase):
    def test_grid(self):
        shapes=verify()
        self.assertEqual(len(shapes),127)
        self.assertEqual([sum(q["stage"]==s for q in shapes) for s in ("edge","rows","replicate")],
                         [96,24,7])
        self.assertEqual(lower_rank(31,FAMILY),4)
        self.assertEqual(len(set(draw(q,0) for q in shapes)),47)
        self.assertNotEqual(order(0),order(2))

    def test_limits(self):
        a=[dict(run=r,repo="torch",lo=1.23,hi=1.4,strict_lo=1.21,speedup_lo=.75,
                valid=1,aa=1,sham=1,delta=4,delta_lo=3,delta_hi=5,stable=1,
                ratio=1.25,old_us=16,new_us=20) for r in range(3)]
        self.assertEqual(classify(a)["robust"],1)
        a[2]["stable"]=0
        self.assertEqual(classify(a)["robust"],0)
        self.assertEqual(classify(a)["harmed"],1)
        a[2]["lo"]=1.20
        self.assertEqual(classify(a)["harmed"],0)
        a[2]["lo"]=1.25
        a[0]["valid"]=0
        self.assertEqual(classify(a)["harmed"],0)

    def test_switches(self):
        rows=[q for q in grid() if q["stage"]=="edge"]
        for q in rows:
            self.assertEqual(q["bx"],32 if q["width"]<512 else 512)
            self.assertEqual(q["tile"],q["boundary"]*(1+int(q["shift"]>0)))
        self.assertEqual(sum(q["bx"]==32 and q["boundary"]==512 for q in rows),8)
