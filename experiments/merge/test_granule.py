from collections import Counter
from unittest import TestCase
from .granule_design import grid,verify,schedule
from .granule_report import expected
from .granule_build import alter


class TimingControls(TestCase):
    def test_counts(self):
        rows=verify()
        self.assertEqual(len(rows),276)
        self.assertCountEqual([r["index"] for r in schedule(1)],range(276))
        self.assertNotEqual(schedule(1),schedule(2))
        self.assertEqual(Counter(r["pr"] for r in rows if r["original"]),{4012:1,4989:1})

    def test_launches(self):
        h,g=[r for r in grid() if r["original"]]
        self.assertEqual(expected(g,"old"),(False,1,6))
        self.assertEqual(expected(g,"w1"),(False,1,6))
        self.assertEqual(expected(g,"w4"),(False,4,2))
        self.assertEqual(expected(g,"new"),(False,16,1))
        self.assertFalse(expected(h,"old")[0])
        self.assertTrue(expected(h,"new")[0])
        self.assertTrue(expected(h,"zero_dense")[0])
        self.assertFalse(expected(h,"dense")[0])
        self.assertFalse(expected(dict(h,off=-1),"zero_dense")[0])

    def test_edits(self):
        k="constexpr int thread_worksize = 16;"
        self.assertEqual(alter(k,4989,"w4"),"constexpr int thread_worksize = 4;")
        with self.assertRaises(AssertionError):
            alter("missing",4989,"w1")
