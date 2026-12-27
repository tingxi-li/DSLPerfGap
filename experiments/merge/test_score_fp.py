"""K3c. Missing cells, exact token pairing and independent validity gates."""
import unittest

from .score_fp_design import grid,order,seed
from .score_fp_report import assert_same,matched,pair_up,TESTS
from .score_path_design import MODELS,grid as initial,seed as original


class MatchedTests(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(sum(len(grid(k)) for k in MODELS),36)
        for k in MODELS:
            cells=initial(k)+grid(k)
            for header,x,y in pair_up(cells,("model","n","q")):
                self.assertEqual(x["prefix"],y["prefix"])
            for r in range(3):
                self.assertNotEqual(seed(k,r),original(k,r))
                self.assertCountEqual(grid(k),order(k,r))

    def test_ids(self):
        x=dict(initial("p70")[0],run=1,request=2,doc="z",token_hash="a"*64,ids="b"*64,
               model_sha="c"*64,eager="d"*64)
        y=dict(x,dtype="fp32",index="0",run="1")
        self.assertEqual(len(assert_same([x,y])),1)
        with self.assertRaises(AssertionError):
            assert_same([x,dict(y,ids="a"*64)])
        with self.assertRaises(AssertionError):
            assert_same([x,y,y])

    def test_gate(self):
        v={k:1 for k in TESTS}
        v.update(index="1",eligible="0",strict=8,argmax=9,valid=8,ratio="1.03",ratio_lo=1.02,ratio_hi=1.04,
                 aa_abs=0.,delta="3",slow20=0,fast10=0,slow2=0,fast2=0,near2=0,dtype="bf16")
        w=dict(v,dtype="fp32",eligible=1,source="K3c",ratio=1.1,delta=8,valid=9)
        x,=matched([v,w])
        self.assertEqual((x["eligible"],x["delta_shift"]),(0,""))
        y,=matched([dict(v,eligible="1",valid=9),w])
        self.assertEqual((y["eligible"],y["delta_shift"]),(1,5))


if __name__=="__main__":
    unittest.main()
