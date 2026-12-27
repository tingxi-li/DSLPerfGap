"""Deterministic tests for intervention matching, causal contrasts and route checks."""
from collections import Counter,defaultdict
from unittest import TestCase

from .fw_dispatch_design import ARMS,THRESHOLDS,cases,cutoff,knob,order,value_seed,verify
from .fw_dispatch_nodes import inspect
from .fw_dispatch_report import FAMILY,contrast,effects,merged,records,totals
from .properties_design import normalized
from .stats import lower_rank


def node(name,x=32,y=32,g=4):
    return [dict(kernel=name,kind=0,block=[x,y,1],grid=[g,1,1],shared=0,status=0)]


def valid(c):
    a=ARMS[c["pr"]]
    assert c["m"]==1 and c["inner"]==128
    out={j:node("cudnn") for j in a[:2]}
    for j in a[2:]:
        value=0 if j=="new" else knob(c,j)
        dx,dy=(value%1024,value//1024) if value else (32,32)
        out[j]=node("NormalSoftmaxForward",dx,dy,c["inner"]//dx)
    return out


class DispatchTests(TestCase):
    def test_design(self):
        grid=verify()
        self.assertEqual(Counter(x["pr"] for x in grid),{38602:120,78321:267,78409:285})
        self.assertEqual(lower_rank(31,FAMILY),2)
        for p in ARMS:
            self.assertTrue(all(order(p,i)!=order(p,i+1) for i in range(3)))
        varying=defaultdict(set)
        by_seed=defaultdict(set)
        for c in grid:
            self.assertEqual(len({value_seed(c,r) for r in range(4)}),4)
            if c["pr"]==78409:
                varying[c["m"],c["n"]].add(value_seed(c,0))
            by_seed[value_seed(c,0)].add((c["pr"],c["size"]))
        self.assertTrue(all(len(v)==1 for v in varying.values()))
        self.assertTrue(all(len(v)==1 for v in by_seed.values()))
        for (m,n),(_,w) in zip(THRESHOLDS,THRESHOLDS[1:]):
            self.assertEqual((cutoff(m),cutoff(m+1)),(n,w))

    def test_softmax_routes(self):
        c=next(x for x in cases(38602) if x["source"]==16)
        traces=valid(c)
        routes=inspect(c,traces,108,2048)
        self.assertEqual(routes["x4"]["grid"],32)
        for key,bad in [("new",node("NormalSoftmaxForward",32,32,8)),
                        ("x4",node("NormalSoftmaxForward",4,64,32)),("x4",node("DifferentForward",4,32,32))]:
            with self.subTest(key=key),self.assertRaises(AssertionError):
                inspect(c,{**traces,key:bad},108,2048)

    def test_requires_twin_and_both_confirmations(self):
        c=next(x for x in cases(38602) if x["source"]==16)
        d=inspect(c,valid(c),108,2048)
        def summarize(twin):
            inputs=[]
            for r in range(3):
                one={a:[20. if a in ("old","aa","x4") else (twin[r] if a=="twin" else 32.)]*31 for a in d}
                t={"cold":dict(samples=one,wall_s=1.)}
                inputs.extend(records(c,r,108,d,t))
            cells=[merged(c,[z for z in inputs if z["arm"]==a]) for a in ARMS[38602][2:]]
            rows=list(effects(cells))
            return next(x for x in totals(rows) if x["policy"]=="focal" and x["subset"]=="all")
        ok=summarize([20.,32.,32.])
        self.assertEqual(ok["rescue"],1)
        self.assertEqual(ok["strict_rescue"],1)
        self.assertEqual(summarize([32.,20.,32.])["rescue"],0)
        self.assertEqual(summarize([32.,32.,20.])["rescue"],0)

    def test_topk_contrast(self):
        entries=[]
        for x in cases(78409):
            for a,ratio in (("new",1.2),("single",1.3),("multi",.9)):
                entries.append(dict(x,arm=a,route="multi" if x["multiblock"] else "single",
                                    ratio=ratio,phase="cold",old_us=24.,new_us=24*ratio,harm=0))
        pairs=list(contrast(entries))
        self.assertEqual(Counter(x["axis"] for x in pairs),{"threshold":75,"rows":18})
        for x in pairs:
            self.assertEqual(x["single"],1.)
            self.assertEqual(x["multi"],1.)
            self.assertEqual(x["n2"]-x["n1"]+x["m2"]-x["m1"],1)

    def test_anonymous_namespace(self):
        old="prefix44_GLOBAL__N__f5c1453c_11_operator_cu_720d1b0116Channels"
        new="prefix44_GLOBAL__N__96a77bb2_11_operator_cu_fw_calls16Channels"
        self.assertEqual(normalized(node(old)),normalized(node(new)))
        self.assertNotEqual(normalized(node(old)),normalized(node(new,g=3)))
        self.assertNotEqual(normalized(node(old)),normalized(node(new+"Alt")))
