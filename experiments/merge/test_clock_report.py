"""Crossed latency experiment. Tests require neither weights nor PyTorch."""
from unittest import TestCase

from .clock_checks import check_block,quality
from .clock_inputs import cells
from .clock_design import ARMS,BLOCKS,CYCLES,N,ROUNDS,SETTINGS,SHAPES,TRIALS,schedule
from .clock_report import (ENDPOINTS,M,RANK,drift,effects,inspect,label,outcome,
                           reduce,sign,status,values)
from .graph_report import by
from .stats import lower_rank


def check():
    good=dict(finite=True,rel_l2=0.,strict=True,exact=True)
    return dict(dynamic=good.copy(),duplicate=good.copy(),pair=good.copy(),
                predictions=16,same_top1=16,local=[dict(pair=good.copy(),old=good.copy(),new=good.copy())])


def make():
    blocks=[]
    for i,order in enumerate(schedule(1949,"qwen",0,16)[3]):
        samples=[]
        for wait,entry,arm in order:
            # Heterogeneous clocks and pairings, with a stable A/A.
            old=(1+3*i) if entry=="graph" else (21-4*i)
            dev=100*old
            host=old
            if arm=="new":
                if entry=="eager":
                    dev*=1.37 if wait=="lead" else .75
                    host*=.6
                else:
                    dev*=1.25
            samples.append(dict(wall=dev*2,event=dev,submit=host,
                                pending=True if wait=="lead" else None,exact=True))
        blocks.append(dict(order=order,samples=samples))
    return blocks


def all_docs():
    checks=[]
    metrics=[]
    for r in ROUNDS:
        for j in range(N):
            c,v=inspect(dict(pr=1949,run=r,request=j),check(),make())
            checks.append(c)
            metrics.extend(v)
    return checks,by(metrics,("metric",))


class Design(TestCase):
    def test_holdout(self):
        rows=[x for i in (*ROUNDS,3) for x in cells(i)]
        self.assertEqual(len(rows),37)
        self.assertEqual(len({x["doc"] for x in rows}),37)
        self.assertEqual(len({x["sha256"] for x in rows}),37)
        self.assertGreaterEqual(min(int(x[m]) for x in rows for _,m in SETTINGS),17*129)
        self.assertEqual(CYCLES,1215*1000*55)

    def test_grid(self):
        for p,m in SETTINGS:
            for h in SHAPES:
                a=schedule(p,m,0,h)
                self.assertEqual(a,schedule(p,m,0,h))
                self.assertNotEqual(a,schedule(p,m,1,h))
                self.assertEqual(len(a),N)
                self.assertEqual(len(a[0]),BLOCKS)
                for trial in a[0]:
                    self.assertCountEqual(map(tuple,trial),TRIALS)

    def test_endpoints(self):
        self.assertEqual((M,ENDPOINTS,RANK),(36,1152,7))
        self.assertEqual(lower_rank(36,1152),7)

    def test_errors(self):
        row=check()
        self.assertTrue(quality(1746,row))
        row["pair"].update(exact=False,rel_l2=.02)
        self.assertTrue(quality(1949,row))
        self.assertFalse(quality(1746,row))
        row["local"][0]["old"]["rel_l2"]=.00501
        self.assertFalse(quality(1949,row))
        row=make()[0]
        check_block(row,row["order"])
        with self.assertRaises(AssertionError):
            check_block(row,list(reversed(row["order"])))
        row["samples"][0]["wall"]=0
        with self.assertRaises(AssertionError):
            check_block(row,row["order"])


class Matched(TestCase):
    def test_ratio_first(self):
        times=[dict(zip(map(tuple,q["order"]),q["samples"])) for q in make()]
        self.assertEqual(len(values(times[0])),12)
        a=reduce(times)
        self.assertAlmostEqual(a["eager_event"]["vs_old"],.75)
        self.assertAlmostEqual(a["eager_submit"]["vs_aa"],.6)
        self.assertAlmostEqual(a["between_wall"]["vs_old"],.6)
        self.assertAlmostEqual(a["between_lead"]["vs_old"],1.37/1.25)
        self.assertAlmostEqual(a["eager_shift"]["vs_aa"],1.37/.75)
        self.assertEqual(a["graph_shift"]["vs_old"],1.)
        specs=[(3,2),(1,4),(7,6),(5,1),(3,3)]
        for t,(a,b) in zip(times,specs,strict=True):
            t["free","graph","old"]["event"]=a
            t["free","graph","new"]["event"]=b
        self.assertAlmostEqual(reduce(times)["graph_event"]["vs_old"],6/7)

    def test_classify(self):
        self.assertEqual(label(1.01,1.2,True),"open")
        self.assertEqual(label(.99,1.,True),"open")
        self.assertEqual(label(.991,1.009,True),"within")
        self.assertEqual(label(1.02,1.09,False),"invalid")
        self.assertEqual(status("invalid","loss"),"invalid")
        self.assertEqual(status("loss","gain"),"loss_gain")
        self.assertEqual(status("gain","within"),"gain_within")

    def test_direction(self):
        checks,data=all_docs()
        summary=effects({},data,True,True)
        q=outcome({},checks,summary,dict(graph_material="1",material="-1"))
        self.assertEqual(q["wall"],"loss_gain")
        self.assertEqual(q["event"],"loss_gain")
        self.assertEqual(q["lead"],"same_loss")
        self.assertEqual(q["eager_before_after"],"gain_loss")
        self.assertEqual(q["prior_reversal"],1)
        self.assertEqual(q["eager_ready"],1)
        self.assertEqual(q["verified"],M*BLOCKS*12)
        self.assertEqual(q["predictions"],M*16)

    def test_stability(self):
        _,data=all_docs()
        q=data["eager_wall",]
        for t in q:
            if t["run"]==2:
                t["duplicate"]=1.016
        self.assertAlmostEqual(drift(q),.016)
        ans=effects({},data,True,False)
        for name in ("eager_wall","between_wall"):
            self.assertEqual(ans[name]["status"],"invalid")
            self.assertEqual(ans[name]["relaxed"],"gain")
        self.assertEqual(ans["graph_wall"]["status"],"loss")
        self.assertEqual(ans["graph_wall"]["matched"],"invalid")
        ans=effects({},data,False,True)
        self.assertTrue(all(x["status"]=="invalid" for x in ans.values()))

    def test_two_parents(self):
        _,data=all_docs()
        x=data["graph_wall",]
        for t in x[:6]:
            t["vs_old"]=.55
        # The extra process guard still detects a 6–6 split in one process.
        self.assertEqual(sign(x),(.9,1.25))
        for t in x[24:31]:
            t["vs_aa"]=.45
        self.assertEqual(sign(x),(.45,1.25))
