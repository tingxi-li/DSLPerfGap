"""On CPU, check the grid caps, paired interventions and repeated-case accounting."""
from collections import Counter
from fractions import Fraction as F
from unittest import TestCase
import numpy as np

from .bags_design import verify as bags
from .segments_design import arms,number,order,plan,phases,route,schedule,sizes,verify
from .segments_report import effects
from .segments_suite import graphs
from .sparse_transfer import summarize


def seq(t,a):
    y=route(t,a)
    v={"f32":"f","i32":"i","i64":"l"}[t["dtype"]]
    j="i" if t["bits"]==32 else "l"
    return [dict(kind=0,shared=0,status=0,grid=[t["segments"],y,1],block=[256,1,1],
                 kernel="_segment_sum_csr_cuda_kernelI"+v+j+"EE")]+([dict(kind=2)] if y>1 else [])


class Reduction(TestCase):
    def test_limits(self):
        grid,pairs=verify()
        self.assertEqual(len(grid),459)
        self.assertEqual(len(pairs),374)
        self.assertEqual(sum(t["switch"] for t in pairs),60)
        self.assertEqual(sum(t["sync"] for t in grid),227)
        self.assertEqual(sum(len(phases(e)) for e in pairs),906)
        self.assertEqual(sum(len(arms(t,s)) for t in grid for s in phases(t)),5109)
        self.assertEqual({q["y"] for q in grid if q["family"]=="test"},{45})
        for n in (1,2,7,2047,2048,2049,4096):
            self.assertEqual(number(4097*n,n,"i32"),2 if n<=2048 else 1)
            self.assertEqual(number(4097*n,n+1,"i32"),1)
            self.assertEqual(number(4097*n,n,"f32"),1)
            self.assertEqual(number(4097*n-1,n,"i64"),1)

    def test_views(self):
        source=verify()[0]
        for e in verify()[1]:
            if e["category"] in ("cross","earlier","later","empty","placebo"):
                lo,hi=(sizes(source[e[k]]) for k in ("source","target"))
                if e["category"] in ("empty","placebo"):
                    self.assertTrue(np.array_equal(lo,hi[:-1]))
                    self.assertEqual(hi[-1],0)
                    self.assertEqual(e["from_y"]-e["to_y"],e["switch"])
                else:
                    self.assertTrue(np.array_equal(lo[:-1],hi[:-1]))
                    self.assertEqual(lo[-1]+1,hi[-1])
                    self.assertEqual(e["to_y"]-e["from_y"],e["switch"])
        self.assertEqual(sorted(g[0]["group"] for g in schedule(2)),list(range(85)))

    def test_sharing(self):
        b=bags()[0]
        z=verify()[0]
        linked=[q for q in z if q["origin"]>=0 and q["dtype"]=="i"+str(q["bits"])]
        self.assertEqual(Counter(q["family"] for q in linked),Counter(lengths=147,lists=18))
        self.assertEqual(len({q["origin"] for q in linked}),165)
        for q in linked:
            v=b[q["origin"]]
            self.assertEqual((v["bags"],v["used"],v["policy"]),(q["segments"],q["values"],q["policy"]))
        x=[dict(a="gain",b="loss"),dict(a="unstable",b="loss"),dict(a="gain",b="gain")]
        t,ct=summarize(x,"a","b")
        self.assertEqual((t["opposite"],t["same_resolved"],t["bounds_gain"],t["sum_loss"]),(1,1,2,2))

    def test_trace(self):
        g=next(g for g in plan()[0] if len(g)==12 and g[0]["sync"])
        c={(t["segments"],t["values"],a):seq(t,a) for t in g for a in arms(t,"write")}
        u=dict(kind="setup",graphs=[dict(segments=m,values=n,arm=a,trace=v) for (m,n,a),v in c.items()])
        graphs(u,g)
        trace=next(t for t in u["graphs"] if t["arm"]=="new" and len(t["trace"])==2)
        trace["trace"].pop()
        with self.assertRaises(AssertionError):
            graphs(u,g)
        for s in ("write","repeat","sync"):
            q=order(g,1,s)
            self.assertEqual(len(q),31)
            self.assertTrue(all(sorted(v)==sorted(q[0]) for v in q))
            self.assertNotEqual(order(g,2,s),q)

    def test_joint(self):
        g=next(g for g in plan()[0] if len(g)==12)
        t,u=g[1:3]
        x={}
        for r in range(3):
            for a in (t,u):
                z={k:[10_000_000]*31 for k in arms(a,"write")}
                if a is u:
                    z["new"]=[10_000_000]*4+[18_000_000]*27
                x[a["index"],"write",r]=z
        h={v["test"]:v for v in effects(x,t,"write",u)}
        self.assertEqual(h["interaction"]["ratio"],F(9,5))
        self.assertEqual(h["interaction"]["label"],"loss")
        self.assertEqual(h["interaction"]["joint_label"],"open")
        self.assertEqual(h["two"]["label"],"inside")
        self.assertEqual(h["one"]["label"],"inside")
