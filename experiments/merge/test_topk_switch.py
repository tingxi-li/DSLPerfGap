from unittest import TestCase

from .check_consumers import rank
from .topk_switch_design import (ARMS,KNOWN,ORDERS,PREP,SPECIAL,REPLICAS,arm,check_paths,
                                 native,plan,schedule,settings,symbol)
from .topk_switch_report import FAMILY,RANK,block,stable,summarize,totals


def fixture(c,custom=None):
    chosen=plan(c)["chosen"]
    # Native matched pair, version gain and loss only at the four large examples.
    result={}
    for order in ORDERS:
        V={}
        for a in ARMS:
            v=100
            if c["known"] and c["n"]>8192 and a in (chosen,"new"):
                v=80 if order=="rise" else 140
            if custom:
                v=custom.get((order,a),v)
            V[order+"_"+a]=[v]*31
        result.update(V)
    return result


class TestSwitch(TestCase):
    def setUp(self):
        self.rows=settings()

    def test_plan(self):
        self.assertEqual(len(self.rows),48)
        self.assertEqual(len(KNOWN),5)
        self.assertEqual(sum(t["known"] for t in self.rows),5)
        self.assertEqual(rank(31,FAMILY),RANK)
        self.assertEqual(RANK,4)
        self.assertEqual(len(REPLICAS),6)
        for key,(n,k) in REPLICAS.items():
            self.assertEqual(key,arm(*native(n,k)))
        self.assertEqual(len({tuple(t["index"] for t in schedule(r)) for r in range(4)}),4)

    def test_native(self):
        def node(b,s):
            return [dict(kind=0,kernel=symbol(b,s),status=0,grid=[1,1,1],block=[b,1,1],shared=0)]
        for t in self.rows:
            nodes={k:node(*v) for k,v in SPECIAL.items()}
            nodes.update(old=node(256,5),aa=node(256,5),new=node(*native(t["n"],t["k"])))
            check_paths(t,nodes)
            nodes["new"][0]["block"][0]+=1
            with self.assertRaises(AssertionError):
                check_paths(t,nodes)

    def test_interactions(self):
        t=next(x for x in self.rows if x["known"] and x["n"]==131072)
        z=list(block(dict(t,run=1),"repeat",fixture(t)))
        self.assertEqual(len(z),40)
        for item in z:
            if item["order"]=="interaction":
                self.assertAlmostEqual(item["ratio"],4/7)
        decision=plan(t)
        z=list(block(dict(t,run=1),"cold",fixture(t,{("rise",decision["capacity"]):70,
                                                      ("rise",decision["block"]):110})))
        q,=[a for a in z if a["order"]=="rise" and a["arm"]=="factorial"]
        self.assertAlmostEqual(q["ratio"],80*100/(110*70))
        self.assertEqual(q["aa"],1)
        self.assertEqual(q["matched"],1)

    def test_drift(self):
        self.assertTrue(stable([100]*31,[105]*31))
        self.assertTrue(stable([10]*31,[11]*31))
        self.assertFalse(stable([40]*31,[43]*31))
        t=self.rows[1]
        z=list(block(dict(t,run=1),"repeat",fixture(t,{("fall","new"):125})))
        self.assertFalse(any(a["matched"] for a in z))

    def test_pipeline(self):
        meta=[]
        times=[]
        for r in range(3):
            for t in self.rows:
                v=dict(t,run=r,rise=str(r),fall=str(3+r),valid=1)
                meta.append(v)
                for phase in PREP:
                    times.extend(block(v,phase,fixture(v)))
        vs,cs,paths=summarize(meta,times)
        self.assertEqual(len(vs),48*2*7*2)
        self.assertEqual(len(cs),48*2*9+27*2*3)
        self.assertEqual(len(paths),96)
        summary=list(totals(paths))
        self.assertEqual(len(summary),30)
        for x in summary:
            if x["subset"]=="known":
                self.assertEqual(x["valid"],5)
                self.assertEqual(x["strict_flip"],4 if x["arm"] in ("native","chosen") else 0)
                if x["arm"] in ("block","capacity","both"):
                    self.assertEqual(x["source"],4)
                    self.assertEqual(x["remain"],0)
        meta[0].update(valid=0)
        v,c,p=summarize(meta,times)
        self.assertEqual(len(vs)-len(v),28)
        self.assertEqual(sum(1-x["valid"] for x in p),2)
