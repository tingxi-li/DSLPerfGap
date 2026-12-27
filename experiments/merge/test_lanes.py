"""Offline boundary and gate tests for L."""
import unittest

from .budget_replay import recover
from .lanes_design import SELECT,Work,grid,output,published,restore,route,sequence,verify
from .lanes_frame import selection
from .lanes_report import FROZEN,confirm,policies,screen


class ForwardTests(unittest.TestCase):
    def test_scope(self):
        records=list(selection())
        self.assertEqual(len(records),33)
        self.assertEqual({int(r["pr"]) for r in records if r["include"]},set(SELECT))
        self.assertEqual(len(verify()),804)
        self.assertEqual(len(published(115013)),28)
        self.assertEqual(len(published(125362)),28)
        self.assertEqual(len(published(97090)),12)
        self.assertEqual(len(published(152380)),2)

    def test_queries(self):
        for p in SELECT:
            first,*other=sequence(p,2)
            queries=[v for v in other if v["core"]]
            self.assertEqual(first["index"],0)
            self.assertFalse(any(x["panel"] for x in queries))
            for strategy in ("path","minimum","maximum","extremes","boundary"):
                self.assertEqual(sorted(z[strategy] for z in queries),list(range(1,17)))
            self.assertEqual({restore(v) for v in [first,*other]},{restore(v) for v in grid(p)})

    def test_transitions(self):
        x=Work((4096,128),(8192,0),"fp16")
        self.assertEqual(route(151917,x,1),"vec16")
        self.assertEqual(route(151917,x._replace(layout="dense"),1),"iterator")
        self.assertEqual(route(151917,x._replace(layout="x4"),1),"iterator")
        self.assertEqual(route(152380,x._replace(layout="x4",params=(8192,64)),1),"pack4")
        self.assertEqual(route(152380,x._replace(layout="x1",params=(8192,64)),1),"fallback")
        self.assertEqual(route(152380,x._replace(params=(16,64)),1),"small")
        self.assertEqual(route(152380,x._replace(shape=(4096,129),params=(17,64)),1),"mixed")
        self.assertEqual(route(97090,Work((4096,),(100,)),0),"multi")
        self.assertEqual(route(97090,Work((4096,),(12285,)),1),"shared")
        self.assertEqual(route(97090,Work((4096,),(12286,)),1),"global")
        f=Work((4,48,720,539),(6,1,1,0,1))
        self.assertEqual(output(125362,f),(4,48,715,539))
        self.assertEqual(route(125362,f,1),"bounds")
        f=Work((4,48,720,539),(5,5,1,0,1))
        self.assertEqual(route(125362,f,1),"fixed5")

    def test_held_independence(self):
        base=grid(115013)
        def trial(q,r):
            a=2 if (q["index"]==1 and r>0) or (q["index"]==2 and r==0) else .5
            return dict(run=r,valid=True,seconds=1,lo=a,hi=a,delta_lo=10,strict_lo=a,stable=1,
                        ratio=a,old_us=10,new_us=a*10,delta=a*10-10,aa=1,aalo=1)
        cells=[confirm(x,[trial(x,j) for j in range(3)],"graph") for x in base]
        group,queries=screen(cells,"weighted",{115013:1})
        self.assertTrue(group["primary"] and group["harm"] and group["consistent"])
        self.assertEqual(group["weighted"],32)
        replay=list(policies(group,queries))
        self.assertEqual(len([v for v in replay if v.get("transfer")]),len(FROZEN))
        z=recover(queries,"uniform",1)
        self.assertAlmostEqual(z["coverage"],1/16)
        self.assertEqual(z["located"],0)
        self.assertAlmostEqual(z["not_screened"],1/16)
        cells[1]["valid"]=0
        group,_=screen(cells,"dev",{115013:1})
        self.assertFalse(group["primary"])
        self.assertIsNone(group["harm"])


if __name__=="__main__":
    unittest.main()
