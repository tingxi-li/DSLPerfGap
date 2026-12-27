from unittest import TestCase
from itertools import product
from .check_consumers import rank
from .soft_pad_design import (PRS,TYPES,EXTRA,CONTROLS,PHASES,SOURCE,EARLY,MARKS,commands,images)
from .soft_pad_report import FAMILY,RANK,block,aggregate
from .soft_round_design import images as earlier
from .shift_design import images as base


class TestColumns(TestCase):
    def test_design(self):
        self.assertEqual(len(CONTROLS),16)
        self.assertTrue(all(v[2]==144 for v in {**CONTROLS,**MARKS}.values()))
        self.assertEqual(EXTRA,1032192)
        self.assertEqual([len(commands(p)) for p in PRS],[175,180])
        self.assertEqual(RANK,rank(31,FAMILY))
        fresh={j for r in range(4) for j in images(r)}
        self.assertEqual(len(fresh),4)
        for r in range(4):
            self.assertFalse(fresh.intersection(earlier(r)+base(r,True)+base(r,False)))

    def test_ratios(self):
        summary=[]
        data=[]
        for p,r in product(PRS,range(3)):
            summary.extend(dict(pr=p,run=r,score=s,valid=1) for s in SOURCE)
            for ph in PHASES:
                seq={}
                for key,(score,a,v) in commands(p).items():
                    duration=100
                    if a==TYPES[0]:
                        if v[0]=="b":
                            duration*=2
                        if v[1]=="b":
                            duration*=3
                    if a==EARLY:
                        duration/=2
                    seq[key]=[duration]*31
                data.extend(block(p,r,ph,seq))
        result=list(aggregate(data,summary))
        self.assertEqual(len(result),490)
        for t in result:
            w={"left":2,"right":3,"joint":6,"split":.5}.get(t["term"],1)
            if t["arm"]==TYPES[1]:
                w=1
            self.assertEqual(t["ratio"],w)
            self.assertEqual(t["strict"],"bounded" if w==1 else "higher" if w>1 else "lower")
        summary[2]["valid"]=0
        self.assertEqual(sum(t["valid"]==0 for t in aggregate(data,summary)),48)
