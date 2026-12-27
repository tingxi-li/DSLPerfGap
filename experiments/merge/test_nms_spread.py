"""Deterministic geometric and reporting tests for the public-anchor extension."""
import unittest
from itertools import product

import numpy as np

from .nms_design import ARMS, greedy, input_seed, labels
from .nms_report import effects
from .nms_spread_design import (FAMILY, GROUPS, MODES, RANK, anchors, certificate, endpoint,
                                grid, key, packed, seed, transformed, unpacked)
from .nms_spread_report import linked, paired, summaries, verify_case


def make(n,c):
    rng=np.random.default_rng(12+n)
    low=rng.random((n,2))
    box=np.concatenate([low,10+rng.random((n,2))],axis=1).astype(np.float32)
    s=rng.integers(0,32,n).astype(np.float32)/32
    return box,s,rng.integers(0,max(c,1),n,dtype=np.int64)


class Geometry(unittest.TestCase):
    def test_actual_sizes(self):
        self.assertEqual((RANK,FAMILY),(6,480))
        self.assertEqual(len(set(seed(r) for r in range(4))),4)
        self.assertEqual(len({key(*t) for t in grid(True)}),30)
        self.assertEqual(len({key(*t) for t in grid(False)}),60)
        self.assertEqual({(x.n,x.classes) for x in anchors()},
                         {(10000,0),*product((10000,20000),(10,80))})
        for x in anchors():
            phase,c=endpoint(x)
            self.assertEqual(c.pr,8925 if x.classes else 8766)
            self.assertEqual(phase,"batch" if x.classes else "one")
            base=make(x.n,x.classes)
            for g in (*GROUPS,x.n):
                a,keep,meta=transformed(base,g,"draw")
                b,reference,_=transformed(base,g,"rank")
                np.testing.assert_array_equal(keep,reference)
                self.assertLess(meta["coord_error"],.001)
                self.assertLess(meta["side_error"],.002)
                self.assertGreaterEqual(len(keep),g)
                self.assertTrue((np.argsort(-a[1],kind="stable")==np.argsort(-b[1])).all())
                if g==x.n:
                    self.assertEqual(len(keep),x.n)
                if g==1:
                    self.assertEqual(max(meta["coord_error"],meta["side_error"]),0)
                    self.assertEqual(packed(a),packed(base))

    def test_roundtrip(self):
        for c in (0,3,7):
            b=make(117,c)
            for t,w in zip(unpacked(packed(b),117),b):
                np.testing.assert_array_equal(t,w)
            for g,mode in product((1,2,4,53,117),MODES):
                z,k,info=transformed(b,g,mode)
                np.testing.assert_array_equal(greedy(*z),k)
                self.assertEqual(certificate(z,k)["kept"],len(k))
                self.assertEqual(info["grid"],g)
        with self.assertRaises(ValueError):
            unpacked(packed(b),123)

    def test_non_cliques(self):
        # Exercise the per-group fallback when the first box cannot suppress every other box.
        n=37
        a,s,i=make(n,1)
        a[::2,:]=[0,0,1.,1.]
        for v in MODES:
            data,result,meta=transformed((a,s,i),5,v)
            self.assertGreater(len(result),meta["occupied"])
            np.testing.assert_array_equal(greedy(*data),result)


def block(q,repeats,ratio=.7):
    return dict(kind="time",order=[list(labels((q,)))]*repeats,inner=1,warm=1 if repeats==3 else 3,
                wall_s=1.,samples={k:[100*(ratio if k==q.new else 1.)]*repeats for k in labels((q,))})


class Verify(unittest.TestCase):
    def test_eligibility(self):
        x=anchors()[0]
        size=x.n*((x.n+63)//64)*8
        p,q=endpoint(x)
        a,k,shape=transformed(make(x.n,0),1,"draw")
        t=certificate(a,k)
        yes=dict(indices=t["oracle"],kept=len(k),exact=True,same_set=True)
        trace={w:dict(yes,native=ARMS[w].native,path="one",calls=1,sizes=[x.n],bytes=size,max_bytes=size)
               for w in (q.old,q.new)}
        numbered=dict.fromkeys(labels((q,)),yes)
        head=dict(kind="input",info=t,paths=trace,ancestor=x.key,input_seed=input_seed(x,3),
                  anchor=packed(a),reference=yes,spread=shape,mode="draw")
        pre=dict(kind="check",phase=p,moment="before",checks=numbered,valid=True)
        memory=dict(kind="memory",phase=p,peak=dict.fromkeys(numbered,20),allocated=100)
        records=[head,pre,memory,dict(block(q,3),phase=p),dict(pre,moment="after"),dict(kind="end_input")]
        for row in records:
            row["key"]=key(x,1,"draw")
        out=dict(inputs=[],arms=[],runs=[])
        def check():
            verify_case(out,records,x,1,"draw",0,(t,shape),None,True)
        check()
        self.assertTrue(out["runs"][0]["valid"])
        records[-2]["checks"]=dict(numbered)
        records[-2]["checks"][q.new]=dict(yes,exact=False,indices="other")
        records[-2]["valid"]=False
        check()
        self.assertEqual(out["runs"][-1]["valid"],0)
        self.assertEqual(out["inputs"][-1]["same_set"],1)
        records[0]["input_seed"]+=1
        with self.assertRaises(AssertionError):
            check()

    def test_effects(self):
        inputs,records=[],[]
        public=[]
        for x in anchors():
            public.append(dict(panel="public",key=x.key,name=endpoint(x)[1].name,decision="gain",ratio=.7))
        for x,g,m in grid(False):
            phase,p=endpoint(x)
            for r in range(3):
                args=dict(key=key(x,g,m),panel="spread",phase=phase,run=r,n=x.n,
                          classes=x.classes,geometry=g,distribution=m)
                ok=not (m=="draw" and g==x.n and r==2)
                inputs.append(dict(args,ancestor=x.key,valid=int(ok),same_set=1,
                                   kept=g,ties=0,kept_ties=0))
                records.append(paired(args,p,dict.fromkeys(labels((p,)),ok),block(p,31,.7 if g==1 else 1.4)))
        obs=list(linked(inputs,list(effects(records)),public))
        result={t["distribution"]:t for t in summaries(obs)}
        for m in MODES:
            self.assertEqual(result[m]["reversed"],20 if m=="draw" else 25)
            self.assertEqual(result[m]["order_only"],5 if m=="draw" else 0)
            self.assertEqual(result[m]["anchor_matches"],5)
            self.assertEqual(result[m]["settings"],5)


if __name__=="__main__":
    unittest.main()
