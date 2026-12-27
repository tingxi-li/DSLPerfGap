"""Control construction and decision robustness for the index-select study."""
import unittest

from .iteration_design import compare_asts,visits,PAIR,ARMS
from .iteration_report import summarize,process,per_run

class Iteration(unittest.TestCase):
    def test_only_assert(self):
        src="def index_select(inp, dim, index):\n    assert (i for i in index)\n    return f(inp, index)"
        end="def index_select(inp, dim, index):\n    return f(inp, index)"
        self.assertEqual(visits(compare_asts(src,end)),["iter"])
        with self.assertRaises(AssertionError):
            compare_asts(src,end.replace("f(inp","g(inp"))

    def model(self,second=100):
        rows=[]
        for r in range(3):
            for q in range(6):
                d=dict(phase="full",model="tiny",length=128,series="wall",run=r,request=q,
                       samples={k:[v]*11 for k,v in zip(ARMS,(100,88,87,99,second))},
                       order=[list(ARMS)]*11)
                rows.extend(process(d,True))
        runs=list(per_run(rows))
        return {s["comparison"]:s for s in summarize(runs)}

    def test_controls(self):
        vals=self.model()
        self.assertEqual(set(vals),set(PAIR))
        self.assertEqual(vals["new"]["shift"],"faster")
        self.assertEqual(vals["remove"]["delta"],-13)
        self.assertEqual(vals["recover"]["delta"],11)
        self.assertEqual(self.model(110)["new"]["shift"],"unstable")

    def test_second_baseline(self):
        records=[]
        for r in range(3):
            for q in range(6):
                d=dict(phase="full",model="tiny",length=128,series="wall",run=r,request=q,
                       samples={k:[v]*11 for k,v in zip(ARMS,(1000,985,983,999,991))},
                       order=[list(ARMS)]*11)
                records.extend(process(d,True))
        found,=[x for x in summarize(per_run(records)) if x["comparison"]=="new"]
        self.assertEqual(found["shift"],"unresolved")
        self.assertEqual(found["ratio"],.985)
        self.assertGreater(found["upper"],.99)
