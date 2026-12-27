"""M. Offline tests of selection, routing and per-gate denominators."""
import unittest

from .graph_report import by
from .lanes_report import policies
from .lm_check import identify,manifest,verify
from .lm_design import (OPS,PHASES,draw,examples,grid,paged,parts,queries,restore,
                        rms,rms_plan,sequence)
from .lm_report import overlap,rates,screen


class DeploymentTests(unittest.TestCase):
    def test_ledgers(self):
        self.assertEqual(set(manifest()),set(OPS))
        tables=verify()
        self.assertEqual(len(tables),940)
        self.assertEqual(sum(x["panel"] and x["dev"] for x in tables),1)
        for p in OPS:
            cases=grid(p)
            self.assertEqual([restore(x) for x in cases[1:17]],queries(p))
            self.assertCountEqual([restore(x) for x in cases if x["panel"]],examples(p))
            for r in range(3):
                seq=sequence(p,r)
                self.assertEqual(seq[0],cases[0])
                self.assertCountEqual(seq,cases)
            for mode in ("minimum","maximum","extremes","path","boundary"):
                self.assertEqual(sorted(x[mode] for x in cases[1:17]),list(range(1,17)))

    def test_plans(self):
        self.assertEqual(rms_plan(3814,rms(3457,128),True),(3456,1,2))
        self.assertEqual(rms_plan(3814,rms(3457,128),False),(3457,4,2))
        self.assertEqual(rms_plan(4153,rms(3457,128),True),(3456,1,1))
        self.assertEqual(rms_plan(4153,rms(1729,512),False),(1728,4,2))
        self.assertEqual(parts(paged(1,4096)),(8,64))
        self.assertEqual(parts(paged(4,4096)),(8,16))
        self.assertEqual(parts(paged(16,4096)),(8,4))
        q=grid(3814)[0]
        t=dict(kind=0,status=0,kernel="rms_norm_kernel",grid=[992,1,1],block=[32,1,1],shared=0)
        self.assertEqual(identify(q,"new",[t])["bx"],32)
        with self.assertRaises(AssertionError):
            identify(q,"old",[t])

    def test_screen(self):
        tables=[]
        for p in OPS:
            g=[dict(x,phase="graph",valid=1,ratio0=.8,ratio1=.8,ratio2=.8,ratio=.8,delta=-4,harmed=0,
                    robust=0,aa_harm=0,adjusted=0,harm2=0,alarm=0,gain=1,seconds0=.2) for x in grid(p)]
            g[1].update(harmed=1,robust=1,ratio=2.,adjusted=1,harm2=1,gain=0,alarm=1)
            for k in ("dev","panel"):
                v,held=screen(g,k)
                self.assertEqual(v["primary"],int(p!=4056 or k=="dev"))
                self.assertEqual(v["harms"],1)
                tables.append(v)
                if p==3814 and k=="dev":
                    t=list(policies(v,held))
                    self.assertEqual(sum(z.get("transfer",0) for z in t),4)
            g[2].update(valid=0)
            self.assertFalse(screen(g,"dev")[0]["primary"])
        rows={x["gate"]:x for x in rates(tables) if x["subset"]=="all"}
        self.assertEqual(rows["dev"]["n"],8)
        self.assertEqual(rows["panel"]["n"],7)

    def test_lineages(self):
        base=verify()
        items=[dict(q,phase=ph,valid=0) for q in base for ph in PHASES]
        records=[dict(pr=q["pr"],index=q["index"],run=i,input=str(draw(q,i))) for i in range(3) for q in base]
        overlap_rows=list(overlap(items,records))
        self.assertEqual(sum(q["both_held"] for q in overlap_rows),64)
        self.assertEqual(set(by(overlap_rows,("op",))),{("rms",),("expert",)})


if __name__=="__main__":
    unittest.main()
