import unittest

from .head_exact import SHAPES,intersection,acc,controls


class ExactTest(unittest.TestCase):
    def test_complete_block(self):
        g=[dict(n="65",run="1",request="4",doc="x",source="a",code=c,projected_exact="1",
                projected="a",valid="1",anchor_valid="1",parent_l2="0") for c in SHAPES]
        self.assertEqual(list(intersection(g))[0]["all_exact"],1)
        g[8].update(projected="other",projected_exact="0")
        t,=intersection(g)
        self.assertEqual((t["exact"],t["all_exact"]),(13,0))
        with self.assertRaises(AssertionError):
            list(intersection(g[:-1]))

    def test_process_weight(self):
        arr=[dict(run=str(j),request=str(i),delta=value,contrast="high_dup",ratio=1.2)
             for j,v in enumerate(((0,),(0,1,2),(4,))) for i,value in enumerate(v)]
        keep={(q["run"],q["request"]) for q in arr}
        self.assertEqual(acc(arr,keep),(2.5,0,4))
        self.assertFalse(controls(arr,keep))
        self.assertEqual(acc(arr,{("1","1")}),(None,None,None))


if __name__=="__main__":
    unittest.main()
