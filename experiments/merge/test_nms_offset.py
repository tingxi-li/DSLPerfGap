from fractions import Fraction
from unittest import TestCase

from .nms_offset_report import f32,rational_iou,totals,verify_pair


class TestOffsets(TestCase):
    def test_exact_arithmetic(self):
        self.assertEqual(rational_iou([[0,0,1,1],[0.5,0,1.5,1]]),Fraction(1,3))
        self.assertEqual(rational_iou([[0,0,0,0]]*2),0)
        self.assertEqual(rational_iou([[0,0,1,1],[1,1,2,2]]),0)

    def test_separate_pair(self):
        a=[[0.,0.,1.,1.],[f32(.33333668),0.,f32(1.33333668),1.]]
        b=[[f32(v+58400.) for v in row] for row in a]
        pair=dict(first=1,rank=1,score=.5,label=73,old=1,new=0,offset=58400.,eligible=1,found=True,
                  tried=1,prior=0,prior_score=.8,original=a,translated=b,before=[0,1],after=[0])
        rec=dict(info=dict(n=3,threshold=.5),maximum=799.,pair=pair)
        v=verify_pair(rec)
        self.assertEqual((v["cross"],v["consistent"],v["score_tie"]),(1,1,0))
        self.assertLess(v["before_iou"],.5)
        self.assertGreater(v["after_iou"],.5)
        with self.assertRaises(AssertionError):
            verify_pair(dict(rec,maximum=798.))
        with self.assertRaises(AssertionError):
            verify_pair(dict(rec,pair=dict(pair,after=[0,1])))
        miss=verify_pair(dict(rec,pair=dict(pair,found=False)))
        self.assertEqual(miss["matched"],0)
        self.assertNotIn("cross",miss)

    def test_group_denominator(self):
        base=dict(origin="fresh",model="faster",eligible=1,stock_new=1,delta=0,ordered=1,moved=1,
                  moved_set=1,prefix=1,final_old=1)
        d=dict(base,delta=1,ordered=0,matched=1,score_tie=0,cross=1,consistent=1)
        obs=[base,d,dict(d,eligible=0),dict(d,origin="synthetic")]
        q,=[t for t in totals(obs) if t["origin"]=="fresh" and t["model"]=="all"]
        self.assertEqual((q["calls"],q["recovered"],q["changed"]),(3,2,1))
        self.assertEqual((q["already_same"],q["crossed"],q["final_changed"]),(1,1,0))
        q,=[t for t in totals(obs) if t["origin"]=="synthetic" and t["model"]=="all"]
        self.assertEqual(q["final_changed"],"")
