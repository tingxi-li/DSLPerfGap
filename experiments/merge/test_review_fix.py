"""CPU tests for SGLang review history and launch/performance records."""
from copy import deepcopy
from random import Random
from unittest import TestCase
from .design import read
from .review_fix_source import ROWS,validate
from .review_fix_design import (ARMS,BLOCKS,BATCHES,CASES,COPIES,MENU,PHASES,Case,schedule)
from .review_fix_check import measures,plans,unpack
from .review_fix_report import classify,recovery


class Revisions(TestCase):
    def test_sources(self):
        x=read(ROWS)
        self.assertEqual(len(validate(x)),7)
        m=deepcopy(x)
        m[1]["kernel1"]="0"*64
        with self.assertRaises(AssertionError):
            validate(m)
        m=deepcopy(x)
        m[2]["parents"]=m[1]["parents"]
        with self.assertRaises(AssertionError):
            validate(m)
        m=deepcopy(x)
        m[-1]["path_digest"]="1"*64
        with self.assertRaises(AssertionError):
            validate(m)

    def test_splits(self):
        self.assertEqual(len(set(CASES)),31)
        for r in range(3):
            self.assertEqual(set(schedule(r)),set(CASES))
        self.assertEqual([Case(b,4096,"normal").extent(108,"grid") for b in BATCHES],[128,64,64,32,32])
        self.assertEqual([Case(b,4096,"normal").requested(108) for b in BATCHES],[128,128,128,128,81])
        for c in CASES:
            self.assertLessEqual(c.live(108),c.requested(108))
            self.assertEqual(c.extent(108,"draft"),32)
            self.assertEqual(c.extent(108,"base"),c.extent(108,"aa"))
            self.assertEqual(c.extent(108,"grid"),c.extent(108,"fixed"))
            if c.mode=="deterministic":
                self.assertEqual(c.requested(108),c.length//256)
                self.assertEqual(c.cap(108),512)

    def test_execution(self):
        c=Case(1,1024,"normal")
        def kernel(name,grid):
            return dict(kind=0,status=0,grid=grid,block=[128,1,1],kernel=name,shared=0)
        plans_by_arm={}
        for a in ARMS:
            x=kernel("_fwd_grouped_kernel_stage1",[1,1,32 if a=="draft" else 128])
            y=kernel("_fwd_kernel_stage2",[1,16,1])
            plans_by_arm[a]=dict(both=[y,x],stage1=[x],stage2=[y])
        self.assertTrue(all(t["with_work"]==32 for t in plans(c,108,plans_by_arm)))
        plans_by_arm["draft"]["stage1"][0]["grid"][-1]=128
        with self.assertRaises(AssertionError):
            list(plans(c,108,plans_by_arm))

    def test_pairs(self):
        rng=Random(6)
        order=[list(range(len(MENU))) for _ in range(BLOCKS)]
        for v in order:
            rng.shuffle(v)
        t=dict(order=order,elapsed_us=[[(i+1)*COPIES for i in v]for v in order],wall_s=1.,exact=[31]*len(MENU))
        points=unpack(t,Random(6))
        self.assertEqual(points["both","draft"],[3]*31)
        self.assertEqual(points["both","base"],[1]*31)
        self.assertEqual(next(v for v in measures(points) if v["contrast"]=="draft")["ratio"],3)
        with self.assertRaises(AssertionError):
            unpack(t,Random(1))
        t["elapsed_us"][1][2]=0
        with self.assertRaises(AssertionError):
            unpack(t,Random(6))

    def test_confirmation(self):
        def decision(a,b):
            return [dict(ratio=r,old_us=8,new_us=r*8,delta=8*(r-1),lo=r,hi=r,
                         delta_lo=8*(r-1),delta_hi=8*(r-1),run=i)for i,r in enumerate([1.0,a,b])]
        self.assertTrue(classify(decision(1.3,1.4))["loss"])
        self.assertFalse(classify(decision(1.2,1.4))["loss"])
        self.assertFalse(classify(decision(1.3,1.4)+decision(1.1,1.4))["loss"])
        tests=[]
        for word in ("draft","fixed","grid","merge","joint","aa"):
            val=1.4 if word=="draft" else 1.
            tests.append(dict(contrast=word,case="x",phase="both",mode="normal",mla=1,
                              length=1024,batch=1,valid=1,**classify(decision(val,val))))
        x,=recovery(tests)
        self.assertEqual((x["draft_loss"],x["recovered"],x["near"],x["fixed_loss"]),(1,1,1,0))
