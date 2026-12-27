"""Factor nesting, exclusion rules and independent endpoint replication."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from .cross import grid,jobs,schedule
from .cross_design import PAIR,GRID,read,main
from .cross_report import label,results


class Cross(unittest.TestCase):
    def test_plan(self):
        with redirect_stdout(StringIO()):
            main()
        cells=grid()
        self.assertEqual(len(list(jobs())),30)
        self.assertEqual(sum(len(x) for x in cells.values()),130)
        self.assertEqual(sum(not r["original"] for g in cells.values() for r in g),93)
        z=read(GRID)
        self.assertEqual(sum(bool(r["exclusion"]) for r in z),6)
        seen=set()
        for key,r in jobs():
            seed,items=schedule(key,r)
            self.assertNotIn(seed,seen)
            seen.add(seed)
            self.assertEqual(sorted(int(c["index"]) for c in items),list(range(len(cells[key]))))

    def test_loss_labels(self):
        harmful=dict(valid=1,lo=1.21,hi=1.3,low=1.19,high=1.31)
        self.assertEqual(label([harmful]*3),"loss")
        self.assertEqual(label([harmful]*3,True),"unresolved")
        self.assertEqual(label([harmful]*2+[{"valid":0}]),"invalid")
        self.assertEqual(label([harmful]*2+[dict(harmful,lo=1.20)]),"unresolved")

    def test_isolation(self):
        z=read(GRID)
        for p in read(PAIR):
            key=p["study"]+"_"+p["id"]
            cs=[r for r in z if r["dataset"]==key and r["loss"]==p["loss"]]
            for factor in cs[0]["factors"].split():
                cells={}
                for c in cs:
                    if c["exclusion"]:
                        continue
                    # Only a switch of this factor changes the synthetic label.
                    out="gain" if factor in c["changed"].split() else "loss"
                    cells[int(c["index"])]=dict(params=c["params"],status=out,adjusted=out,valid=0)
                edges,x=results(key,cells,p,cs)
                self.assertGreater(len(edges),0)
                self.assertEqual(x["factors"],factor)
                self.assertEqual(x["any_scalar"],int(factor!="kv_vector"))
                self.assertEqual(x["replicated"],1)
                self.assertEqual(x["restored"],int(x["minimum"]==1 and factor!="kv_vector"))
                cells[int(cs[-1]["index"])]["status"]="invalid"
                _,x=results(key,cells,p,cs)
                self.assertFalse(x["replicated"])


if __name__=="__main__":
    unittest.main()
