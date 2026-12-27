"""Absolute model latency and relative improvements can imply different packings."""
from fractions import Fraction as F
from unittest import TestCase

from .coat_layout import one,select,summarize,classify,VERSIONS


def record(parent,merge,request,run,miss=False):
    keys=sum(VERSIONS.values(),())
    yes=dict(finite=True,top=True,rel_l2=0.)
    matched=dict(layouts={k:yes for k in keys})
    scores=[]
    times={}
    for j,name in enumerate(("together","split")):
        scores.append(dict(layout=name,reference={k:dict(yes,top=not miss) for k in keys},
                           parent={k:yes for k in keys},quality={k:dict(valid=True) for k in keys}))
        for k in keys:
            times[name+"-"+k]=[(parent if k in VERSIONS["parent"] else merge)[j]]*21
    return dict(**one(matched,scores,dict(samples=times)),run=run,request=request)


class Packing(TestCase):
    def test_speedup_vs_latency(self):
        # 100 -> 60 has the greater speedup, but 70 -> 50 has the lower latency.
        rows=[record((100,70),(60,50),j,r) for r in range(3) for j in range(9)]
        effect=summarize({},rows)
        self.assertEqual(effect["pick_speedup"],"together")
        self.assertEqual(effect["merge_better"],"split")
        self.assertEqual(effect["control_joint_use_speedup"],"slower")
        self.assertEqual(effect["use_parent"],"faster")
        self.assertEqual(effect["use_merge"],"faster")
        self.assertEqual(effect["reversal"],0)

    def test_first_round_and_exclusions(self):
        rows=[record((100,150),(100,110 if not r else 80),j,r,r==1 and j==2)
              for r in range(3) for j in range(9)]
        e=summarize({},rows)
        self.assertTrue(e["valid"] and not e["native"])
        self.assertEqual(e["pick_merge"],"together")
        self.assertEqual(e["merge_better"],"split")
        self.assertEqual(e["reversal"],1)
        self.assertEqual(e["native_misses"],1)
        rows[17]["comparable"]=0
        self.assertEqual(summarize({},rows)["merge_better"],"invalid")

    def test_margins(self):
        self.assertEqual(select(1),"tie")
        self.assertEqual(classify(1,1,F(101,100),F(120,100)),"open")
        self.assertEqual(classify(1,1,F(90,100),F(99,100)),"open")
        self.assertEqual(classify(1,0,F(1),F(1)),"unstable")
        self.assertEqual(classify(1,1,F(1),F(1)),"bounded")
