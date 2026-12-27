"""CPU-only invariants for the ATen replication frame, scheduling, launch audit and gate."""
from collections import Counter
import unittest

from .aten_check import identify
from .aten_design import (ANCHOR,FIXED,grid,held,item,offset,published,route,sequence,verify)
from .aten_extract import SELECT
from .aten_frame import classify,entries,revisions
from .aten_report import cells,offsets,screen


class AtenTests(unittest.TestCase):
    def test_frame(self):
        self.assertEqual(len(revisions()),8)
        oid="5a"*20
        obj=b"100644 a\0"+bytes.fromhex(oid)
        self.assertEqual(dict(entries(obj)),{"a":oid})
        self.assertEqual(classify(38534,"Revert a",{"SoftMax.cu":["a","b"]})[0],"exclude")
        self.assertEqual(classify(38557,"a",{"SoftMax.cu":["a","b"]})[0],"include")

    def test_public(self):
        self.assertEqual(published(107287)[0][:3],(6272,1024,"fp32"))
        self.assertEqual(published(46170)[0][:5],(1024,512,"fp32","aligned",1))
        self.assertEqual(published(122970)[0][:2],(4096,12160))
        self.assertEqual(published(144679)[0][:2],(4096,1025))
        rows=verify()
        self.assertEqual(len(rows),1223)
        self.assertEqual(sum(q["public"] for q in rows),211)
        self.assertEqual(sum(q["visible"] for q in rows),123)
        self.assertEqual(sum(q["occurrences"] for q in rows),227)
        self.assertEqual(sum(q["core"] for q in rows),136)
        self.assertEqual(sum(q["stage"]=="query" for q in rows),128)

    def test_policy(self):
        for p in SELECT:
            dev,examples=published(p)
            self.assertFalse(set(held(p))&set(examples))
            for r in (0,1,2):
                g=sequence(p,r)
                self.assertEqual(g[0]["index"],0)
                self.assertEqual(sorted(q["index"] for q in g),list(range(len(g))))
                for method in FIXED:
                    self.assertEqual(sorted(q[method] for q in g if q["core"]),list(range(17)))

    def test_edges(self):
        self.assertEqual([route(144679,item(1,n),"new") for n in (2048,2049,9216,9217,9220,12252,12256)],
                         ["persistent","register","register","general","shared","shared","general"])
        self.assertEqual(route(122970,item(5,4096,layout="x1"),"new"),"general")
        self.assertEqual(offset("bias1"),(0,0,1))
        x=item(32,512,layout="bias1")
        self.assertEqual(route(107287,x,"old"),"vector")
        self.assertEqual(route(107287,x,"new"),"two")
        self.assertEqual(route(107287,item(32,512,layout="scale4"),"new"),"vector")
        self.assertEqual(route(46170,item(32,512,g=8,h=7),"new"),"warp-iter")
        self.assertEqual(route(46170,item(32,512,g=8,h=8),"new"),"block-iter")
        self.assertEqual(route(70271,item(16,513),"old"),"fallback")
        self.assertEqual(route(70271,item(16,513),"new"),"masked")

    def test_path(self):
        z=dict(kind=0,kernel="cunn_SoftMaxForwardReg",status=0,grid=[2,1,1],block=[1024,1,1])
        identify(dict(op="softmax",new="register"),"new",[z])
        with self.assertRaises(AssertionError):
            identify(dict(op="softmax",new="general"),"new",[z])

    def test_decision(self):
        x=grid(107287)
        for q in x:
            q.update(phase="graph",ratio0=.8,ratio1=.8,ratio2=.8,ratio=.8,
                     valid=1,harmed=0,gain=1,alarm=0,robust=0,adjusted=0,harm2=0,aa_harm=0)
            if q["layout"]=="scale1":
                q.update(harmed=1,ratio=2.,robust=1,gain=0)
        out,heldset=screen(x,"weighted",{107287:1})
        self.assertEqual((out["examples"],out["weighted"],out["primary"],out["harm"]),(100,102,1,1))
        out,aligned=screen(x,"panel",{107287:1},True)
        self.assertEqual((out["harm"],len(aligned)),(0,12))
        heldset[0]["valid"]=0
        self.assertFalse(screen(x,"dev",{107287:1})[0]["primary"])


if __name__=="__main__":
    unittest.main()
