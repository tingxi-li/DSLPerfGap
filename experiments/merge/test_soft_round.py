from unittest import TestCase
from itertools import product
from struct import pack,unpack

from .check_consumers import rank
from .shift_design import images as prior
from .soft_round_design import (PRS,BASE,LEVELS,TYPES,PHASES,SOURCE,images,commands,entry)
from .soft_round_report import FAMILY,RANK,block,classify


class TestFinalDivision(TestCase):
    def test_design(self):
        self.assertEqual(entry()["site"],454)
        self.assertEqual(len(commands()),205)
        self.assertEqual(rank(31,FAMILY),RANK)
        self.assertEqual(RANK,4)
        fresh={images(i)[0] for i in range(4)}
        self.assertEqual(len(fresh),4)
        self.assertFalse(any(fresh.intersection(prior(i,f)) for i in range(4) for f in (True,False)))

    def test_small(self):
        for code,v in LEVELS.items():
            self.assertEqual(unpack("<f",pack("<f",v))[0],v)
            if code!="keep":
                self.assertLess(v,2.**-35)
                self.assertEqual(unpack("<e",pack("<e",v))[0],0.)
        self.assertLess(LEVELS["140"],2.**-126)
        self.assertGreater(LEVELS[BASE],2.**-126)

    def test_block(self):
        timings={}
        for key,(penalty,arm,level) in commands().items():
            x=10
            if penalty=="native" and level=="140" and arm=="rounddiv":
                x=15
            timings[key]=[x]*31
        ledger=[]
        obs=[]
        for p,r in product(PRS,range(3)):
            ledger.extend(dict(pr=p,run=r,score=s,valid=1) for s in SOURCE)
            for name in PHASES:
                obs.extend(block(p,r,name,timings))
        table=list(classify(obs,ledger))
        self.assertEqual(len(table),1140)
        self.assertEqual(sum(x["strict"]=="higher" for x in table),8)
        self.assertTrue(all(x["label"]=="bounded" for x in table if x["arm"]==TYPES[1]))
        ledger[0].update(valid=0)
        self.assertEqual(sum(not t["valid"] for t in classify(obs,ledger)),114)
