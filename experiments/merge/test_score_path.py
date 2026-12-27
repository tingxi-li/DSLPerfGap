"""Offline checks of the K3b scope definitions and paired estimators."""
import unittest

from .score_path_assets import MODELS,MAXLEN
from .score_path_design import TEXT,PHASES,assignment,compare,documents,expected,grid
from .score_path_report import estimate,forecast,offsets,results


class AttentionTests(unittest.TestCase):
    def test_sample(self):
        docs=documents()
        self.assertEqual(len(docs),9)
        self.assertEqual(sum(len(grid(k)) for k in MODELS),40)
        for k in MODELS:
            self.assertGreaterEqual(min(int(t[k+"_length"]) for t in docs.values()),MAXLEN)
            for q in grid(k):
                n=q["layers"]
                self.assertEqual(q["n"],q["q"]+q["prefix"])
                self.assertEqual(q["rows"],q["q"]*q["heads"])
                for stem in ("a","b"):
                    for part,m in (("first",1),("half",n//2),("old",0),("aa",0),("new",n)):
                        plan=assignment(stem+"_"+part,n)
                        self.assertEqual(len(plan),n)
                        self.assertEqual(sum(s=="new" for p,s in plan),m)
                self.assertEqual(expected("default_new",q),{})

    def test_paths(self):
        q=next(t for t in grid("q3") if t["n"]==1025)
        self.assertEqual(expected("b_first",q),{"general":27,"persistent":1})
        self.assertEqual(expected("a_half",q),{"general":28})
        q=next(t for t in grid("qwen") if t["n"]==9216)
        self.assertEqual(expected("b_half",q),{"register":12,"shared":12})
        self.assertEqual(expected("b_restore",q),{"shared":24})

    def test_process(self):
        x=[dict(run=i,request=j,doc=str(i*3+j),valid=1,strict=1,argmax=1,
                ratio=1.06,delta=6,old_us=100,new_us=106,aa=1.,aa_delta=0.) for i in range(3) for j in range(3)]
        self.assertTrue(estimate(x)["slow5"])
        x[0]["ratio"]=1.
        self.assertTrue(estimate(x)["slow5"])
        x[1]["ratio"]=1.
        self.assertFalse(estimate(x)["slow5"])
        x[0]["valid"]=0
        self.assertFalse(estimate(x)["eligible"])

    def test_forecast(self):
        q=grid("p70")[0]
        runs=[]
        for r in range(3):
            for j in range(3):
                for phase in PHASES:
                    for a,b in compare(phase):
                        v=dict(**q,run=r,request=j,doc=str(r*3+j),phase=phase,base=a,arm=b,pr=TEXT.get(a[0],"sdpa"),
                               valid=1,strict=1,argmax=1,ratio=1.5,delta=5,old_us=10,new_us=15,aa=1.,aa_delta=0.)
                        if phase=="full":
                            v.update(delta=30,old_us=60,new_us=90)
                        runs.append(v)
        self.assertEqual(len(list(results(runs))),30)
        t=list(offsets(list(forecast(runs))))
        self.assertEqual(len(t),8)
        self.assertTrue(all(v["error"]==0 for v in t if v["scope"]=="new"))
        self.assertTrue(all(v["error"]==25 for v in t if v["scope"]=="first"))


if __name__=="__main__":
    unittest.main()
