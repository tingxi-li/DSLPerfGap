"""No GPU is needed to check panel membership and decision leakage."""
import unittest

from .ggml_design import PUBLIC,REPO,inputs,phases
from .ggml_report import gate,panels,compare_published,plan,context


class GgmlTest(unittest.TestCase):
    def test_parameters(self):
        grids=plan()
        self.assertEqual(len(grids),9)
        self.assertEqual(sum(len(x) for x in PUBLIC.values()),16)
        self.assertEqual((len(REPO[28713]),len(set(REPO[28713]))),(173,171))
        self.assertEqual(len(REPO),7)
        def keys(pr):
            return {(x["n"],x["m"],x["y"],x["z"]) for x in grids[pr]}
        self.assertEqual(keys(18343),keys(18362))
        for values in grids.values():
            self.assertEqual(sum(x["core"] for x in values),17)
            self.assertEqual(sum(x["dev"] for x in values),1)
            for key in ("extremes","path","maximum","minimum","boundary"):
                self.assertEqual(sorted(x[key] for x in values[:17]),list(range(17)))
            self.assertTrue(all(x["stride"]==1 for x in values))
            self.assertTrue(all(not (x["repo"] or x["public"]) for x in values[1:17]))

    def test_route(self):
        inputs0=inputs(18343)
        self.assertEqual({x["stratum"] for x in inputs0},{"cub"})
        cells={(x["m"],x["n"]):x for x in inputs(18930)}
        self.assertEqual(phases(cells[1,1025]),("direct","graph"))
        self.assertEqual(phases(cells[2,1025]),("direct",))
        self.assertEqual(phases(cells[2,1024]),("direct","graph"))
        top={(x["m"],x["n"]):x for x in inputs(28713)}
        self.assertEqual(top[108,1024]["stratum"],"bitonic")
        self.assertEqual(top[109,1024]["stratum"],"radix")
        self.assertEqual(top[1,1024]["stratum"],"cub")
        self.assertEqual(top[1,4097]["stratum"],"radix")

    def test_gates(self):
        self.assertTrue(gate([.5,1.2])["passed"])
        self.assertFalse(gate([.5,1.21])["passed"])
        tests=[dict(**x,phase="direct",valid=1,ratio0=.8,ratio1=.8,ratio2=.8,ratio=.8,
                    alarm=0,harmed=0,aa_harm=0,strict=0,gain=1,seconds0=1.) for g in plan().values() for x in g]
        self.assertEqual(len(list(compare_published(tests))),5)
        # A supplemental-only regression is not an evaluation target for the 16-query set.
        for x in tests:
            if x["pr"]==18362 or not x["core"]:
                x.update(harmed=1,gain=0)
            if x["pr"]==33137 and x["dev"]:
                x["ratio1"]=1.4
        gates,scores=panels(tests)
        extended,all_scores=panels(tests,diagnostics=True)
        self.assertEqual(len(scores),8*6*7)
        self.assertEqual(len(all_scores),9*6*7)
        self.assertEqual(len(extended),20)
        self.assertEqual(sum(x["primary"] and x["harm"] for x in gates),0)
        g,=[x for x in gates if x["pr"]==33137 and x["gate"]=="anchor"]
        self.assertEqual((g["primary"],g["stable"]),(1,0))
        tests[2]["valid"]=0
        new,_=panels(tests)
        self.assertFalse(next(x for x in new if x["pr"]==tests[2]["pr"])["primary"])
        self.assertFalse(list(context(tests)))
