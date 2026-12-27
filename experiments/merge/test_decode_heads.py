import math
from itertools import product
import unittest

from .decode_heads_design import (ARMS,BLOCKS,LENGTHS,MENU,SHAPES,Shape,schedule)
from .decode_heads_check import timing,match
from .decode_heads_report import across,labels,within,durations


class HeadTests(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(len(SHAPES),14)
        self.assertEqual(len(MENU),126)
        self.assertEqual(ARMS["aa"],(4,4))
        self.assertEqual(ARMS["bb"],(64,64))
        for r in range(3):
            assignments=schedule(r)
            self.assertEqual(sorted(v["n"] for v,_ in assignments),list(LENGTHS))
            self.assertTrue(all(sorted(ids)==list(range(5)) for _,ids in assignments))
        with self.assertRaises(AssertionError):
            Shape("compact",14,4,64).verify()
        for shape in SHAPES.values():
            shape.verify()
            p=shape.pitches()
            self.assertEqual(p["a"][2],shape.d+2 if shape.layout=="compact" else 130)
            self.assertEqual(p["q"][1],shape.d if shape.layout=="compact" else 128)
            self.assertEqual(p["k"][1],shape.k*shape.d if shape.layout=="compact" else 1024)

    def test_mapping_math(self):
        # Independent tiny dot, exponent and value reduction, across all 14 representations.
        v=[.03*(i-6) for i in range(14)]
        def f(q,k,width):
            qs=[q]*64+[0.]*(width-64)
            logits=[sum(x*y for x,y in zip(qs,[a]*64+[0.]*(width-64),strict=True))/8
                    for a in (k+.25,k+.5)]
            e,h=map(math.exp,logits)
            return (k*e-h)/(e+h)
        expected=[f(x,i//7,64) for i,x in enumerate(v)]
        for shape in SHAPES.values():
            qs=[v[j] for j in shape.query()]
            kv=shape.cache()
            r=[f(x,kv[i//(shape.h//shape.k)],shape.d) for i,x in enumerate(qs)]
            self.assertEqual([r[j] for j in shape.recover()],expected)

    def test_schedule(self):
        s=[list(range(len(MENU))) for _ in range(BLOCKS)]
        t=dict(kind="time",samples=[[160]*BLOCKS for _ in MENU],exact=[BLOCKS]*len(MENU),
               order=s,wall_s=2)
        measurements=timing(t)
        self.assertEqual(len(measurements),126)
        self.assertEqual(set(measurements[MENU[-1]]),{10})
        s[0][0]=1
        with self.assertRaises(AssertionError):
            timing(t)

    @staticmethod
    def examples():
        # Common-mode block noise larger than the signal. Make one unprimed
        # screen different, so including it in the held bounds is detectable.
        for n,r,j in product(LENGTHS,range(3),range(5)):
            a={}
            for code,arm in MENU:
                z=SHAPES[code]
                g,m=ARMS[arm]
                both=(g==64)*(m==64)
                bias=.125*(arm=="aa")-.25*(arm=="bb")
                d=(g==64)*z.k/4+(m==64)*z.d/64+both*.25+bias
                if r==0:
                    d+=12*(g==64)
                a[code,arm]=[10+j+i%4+d for i in range(BLOCKS)]
            yield dict(n=n,run=r,request=j,doc=str(5*r+j),valid=dict.fromkeys(SHAPES,1),samples=a)

    def test_paired_contrasts(self):
        data=list(self.examples())
        s,t=labels(list(within(data)),list(across(data)))
        self.assertEqual(len(s),546)
        self.assertEqual(len(t),87)
        self.assertEqual(len(list(durations(data,s))),378)
        def row(k,d,name):
            x,=[w for w in s if w["contrast"]==name and w["layout"]=="fixed" and
                 (w["n"],w["h"],w["k"],w["d"])==(65,16,k,d)]
            return x
        b=row(8,64,"balance")
        self.assertEqual(b["delta0"],13.)
        self.assertEqual((b["delta"],b["lo"],b["hi"],b["half"]),(1.,1.,1.,"higher"))
        self.assertEqual(row(2,64,"balance")["sign"],"lower")
        self.assertEqual(row(2,64,"interaction")["delta"],.25)
        self.assertEqual(row(2,64,"joint")["alternatives"],4)
        self.assertEqual(row(2,64,"joint")["lo"],1.375)
        self.assertTrue(all(v["delta"]==-1 for v in t if v["axis"]=="width"))
        self.assertTrue(all(v["delta"]==0 for v in t if v["axis"]=="query"))
        self.assertTrue(all(v["delta"]==0 for v in t if v["axis"]=="layout"))

    def test_matching(self):
        orig=dict(doc="doc",run=2,request=4,n=65,inputs="QKV",token_digest="id",
                  page_digest="cache",history="prefix",reference="old")
        x=dict(**orig,model="qwen",arm="new",valid=1,output="result")
        probe=dict(**orig,source="result")
        match([probe],[x])
        self.assertTrue(probe["anchor_valid"])
        with self.assertRaises(AssertionError):
            match([dict(probe,page_digest="wrong")],[x])

    def test_head_count_and_pitch_are_both_preserved(self):
        import json
        from .decode_heads_check import launches
        from .decode_heads_design import COPIES
        rec=dict(copies=[1,COPIES],pointer_groups=1,bytes=123,shapes={},plans={})
        for name,c in SHAPES.items():
            rec["shapes"][name]=dict(**c.coordinates(),pitches=c.pitches(),split=64,block=16)
            rec["plans"][name]={a:dict(nodes=2,other="a"*64,calls=dict(paged=1,reduce=1),
                                    launch={f"paged/{c.k}/{g}/1/128/4096":1,
                                            f"reduce/1/{c.h}/1/128/4096":1})
                                for a,(g,r) in ARMS.items()}
        out=list(launches(json.loads(json.dumps(rec))))
        self.assertEqual(len(out),126)
        self.assertTrue(all(v["k"] in (2,4,8) and len(v["k_pitch"].split())==4 for v in out))
        rec["shapes"][name]["k"]=c.pitches()["k"]
        with self.assertRaises(AssertionError):
            list(launches(rec))
